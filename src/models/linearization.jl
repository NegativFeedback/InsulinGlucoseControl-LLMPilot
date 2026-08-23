# src/models/linearization.jl
#
# Operating points and gain scheduling:  tex/main.tex [TEX:gain-schedule]
#
# Linearization as a SUBTOOL, not as something a controller does privately.
#
# ── WHY THIS IS ITS OWN THING ────────────────────────────────────────
#
# An earlier version had the linear MPC re-linearize about the current
# estimate every tick. That is *successive linearization*, and choosing it
# is a control-architecture decision — it makes the closed loop non-LTI,
# discards every standard LTI guarantee, and hides the operating points
# inside a controller where nothing else can see, test, or reuse them.
#
# The shape here instead: linearization produces a FIRST-CLASS ARTIFACT,
# before any simulation runs, at a set of operating points the user
# chooses. A linear controller then consumes that artifact. Consequences
# that follow from making it explicit rather than incidental:
#
#   * the operating points are inspectable, and a run can state which ones
#     it used;
#   * the same `LinearizedModel` can be shared by a controller and an
#     estimator, so both are guaranteed to be linearizing about the SAME
#     points — which a per-component private linearization cannot promise;
#   * a plain (un-extended) Kalman filter becomes possible at all, since
#     it needs a genuinely linear model rather than one re-derived per
#     tick;
#   * whether to linearize once, at N points, or continuously is a
#     decision made at the call site instead of baked into a controller.
#
# ── WHAT IS DEFERRED TO THE USER, DELIBERATELY ───────────────────────
#
# Number of points, and the state values at each: both user-dictated, with
# defaults supplied per model via `default_operating_points`. The defaults
# exist so a call with no arguments works; they are NOT a recommendation
# about where a given model should be linearized, which is a modelling and
# control judgment. `default_operating_points` is the extension point —
# define a method for a model and every consumer picks it up.
#
# Runtime point SELECTION is likewise pluggable (`selector`), because
# "which linearization applies right now" is a design question with
# defensible different answers (nearest in state space, scheduled on the
# observable, time-based). The default is nearest-in-SCALED-state, using
# `state_scales` so a 100 mmol state does not dominate a 1e-3 one; that is
# a reasonable default, not a claim about what is correct.

"""
    OperatingPoint

One point about which a model is linearized: the state, the control and
disturbance inputs held there, and the time.

`label` is carried so a trace or report can say WHICH point was used
rather than an index into an unnamed list.
"""
struct OperatingPoint
    label::Symbol
    x::Vector{Float64}
    u::Vector{Float64}
    d::Vector{Float64}
    t::Float64
end

function OperatingPoint(label::Symbol, x::AbstractVector{<:Real};
                         u = nothing, d = nothing, t::Real = 0.0)
    return OperatingPoint(label, collect(float.(x)),
                          u === nothing ? Float64[] : collect(float.(u)),
                          d === nothing ? Float64[] : collect(float.(d)),
                          Float64(t))
end

"""
    default_operating_points(model) -> Vector{OperatingPoint}
    default_operating_points(model, n::Int) -> Vector{OperatingPoint}

MODEL-BASED DEFAULTS for where to build_linearization, and how many points.

The generic fallback returns ONE point at the model's own nominal state
(`nominal_state`), because one point is the only choice that needs no
knowledge of the model's physiology. Anything better is model-specific and
belongs in a method on the model — that is the intended extension point,
and it is left open on purpose rather than guessed at here.

The `n`-argument form asks a model for `n` points. The fallback refuses
rather than inventing a spread: interpolating operating points across a
state space without knowing which directions are physiologically
meaningful produces linearizations about states the plant never visits.
Define a method to say where a given model's points should go.
"""
function default_operating_points(model::AbstractModel)
    return [OperatingPoint(:nominal, nominal_state(model))]
end

"""
    equilibrium_basal(model; glucose = nothing, u_max = nothing, atol = 1e-6) -> Float64

The constant insulin input that holds `model` at `glucose`, IN THE MODEL'S
OWN INPUT UNITS.

# WHY THIS IS NEEDED, AND WHAT IT CATCHES

`default_therapy` derives a basal rate from body weight (0.55 U/kg/day)
and reports it in mU/min. That is a CLINICAL quantity and it is unit-blind:
`unit_system` assumes every model takes insulin in mU/min, nothing enforces
it, and a model whose input is on a different scale is silently mis-served.

Measured on the UVA/Padova reproduction: the weight rule gives 13.368,
while the input that actually holds that model at fasting is ~0.06 -- a
factor of roughly 200. Delivered open-loop, that drove glucose to
-14.6 mg/dL with 99% of samples below range, and it did not error.

This function answers the same question the clinical rule is a PROXY for --
"what insulin holds this subject steady?" -- but asks the model instead of
a population heuristic, so the answer is in whatever units the model
actually uses.

# ZERO IS A LEGITIMATE ANSWER, NOT A FAILURE

The Bergman minimal model returns exactly 0.0, and that is correct rather
than a solver problem: its glucose equation is
`dG/dt = -(p1 + X) G + p1 Gb`, which already rests at the basal glucose Gb
when remote insulin action X is zero. Bergman folds basal insulin into its
`Ib` parameter, so the EXOGENOUS input needed to hold it steady genuinely
is nothing. Callers comparing against this value must treat 0 as "this
model has no exogenous basal requirement" -- see `check_basal_scale`, which
declines to judge rather than reporting an infinite ratio.

# A ONE-DIMENSIONAL ROOT FIND ON TOP OF `find_equilibrium`

For a candidate input, every state is solved to equilibrium and the
resulting glucose read off. Glucose falls monotonically in insulin, so
bisection is enough and needs no derivative. `u_max` defaults to a
bracket found by doubling, so a model on any scale is handled without
being told which.
"""
function equilibrium_basal(model::AbstractModel; glucose = nothing,
                            u_max = nothing, atol::Real = 1e-6)
    nu = length(control_input_names(model))
    nu >= 1 || throw(ArgumentError(
        "$(nameof(typeof(model))) has no control input to solve for"))
    obs   = glucose_observable(model)
    names = state_names(model)
    x_nom = collect(float.(nominal_state(model)))
    target = glucose === nothing ? observable_value(model, obs, x_nom) : Float64(glucose)
    d = zeros(length(disturbance_input_names(model)))

    # Glucose at equilibrium for a given constant input.
    function g_at(uu)
        u = zeros(nu); u[1] = uu
        xe, _, _ = find_equilibrium(model, x_nom, u, d, 0.0; atol = 1e-9)
        return observable_value(model, obs, xe)
    end

    g0 = g_at(0.0)
    g0 <= target && return 0.0        # already at or below target with no insulin

    # BRACKET BY DOUBLING rather than assuming a scale. The whole point is
    # that the model's input magnitude is not known in advance.
    hi = u_max === nothing ? 1e-6 : Float64(u_max)
    for _ in 1:80
        g_at(hi) <= target && break
        hi *= 2
        hi > 1e12 && throw(ArgumentError(
            "no insulin input up to 1e12 brings $(nameof(typeof(model))) to " *
            "glucose $target; the model may not respond to its first control input."))
    end

    lo = 0.0
    for _ in 1:200
        mid = 0.5 * (lo + hi)
        (hi - lo) <= atol * max(1.0, hi) && return mid
        g_at(mid) > target ? (lo = mid) : (hi = mid)
    end
    return 0.5 * (lo + hi)
end

"""
    glucose_operating_points(model, levels; u, d, labels, atol) -> Vector{OperatingPoint}

Operating points at prescribed GLUCOSE CONCENTRATIONS, with every other
state solved to equilibrium at that glucose.

`levels` are in the model's own glucose units — mmol/L for Hovorka, mg/dL
for Bergman and the UVA/Padova reproduction. `unit_system` is the authority
on which; nothing here converts.

# WHY THIS IS NOT `default_operating_points(model, 3)`

`default_operating_points` refuses to place more than one point, and that
refusal is correct: WHERE the points sit is a modelling decision, and
sweeping a state space blindly linearizes about states the plant never
visits. This function does not overturn that. It requires the caller to
NAME the glucose levels, and only then does the arithmetic of finding the
matching equilibria — which is the part that should not be done by hand.

# THE GLUCOSE STATE IS PINNED, THE REST ARE FREE

Each point is found by holding the glucose state at the requested value and
running `find_equilibrium` over the remaining states. This is exactly the
case `find_equilibrium`'s `free_states` argument and free-block residual
exist for: at 14 mmol/L a Hovorka subject is genuinely not at equilibrium —
glucose is falling — so a whole-state residual would report failure for a
solve that did precisely what was asked.

An operating point that does not converge is RETURNED ANYWAY with a
warning, not silently dropped. Dropping it would change the number of
points, and hence the schedule, without the caller being told; a poorly
converged point still linearizes to something usable, and the residual is
the caller's to judge.
"""
function glucose_operating_points(model::AbstractModel,
                                   levels::AbstractVector{<:Real};
                                   u::Union{Nothing,AbstractVector{<:Real}} = nothing,
                                   d::Union{Nothing,AbstractVector{<:Real}} = nothing,
                                   labels::Union{Nothing,AbstractVector{Symbol}} = nothing,
                                   atol::Real = 1e-8)
    isempty(levels) && throw(ArgumentError("`levels` is empty"))
    labels === nothing || length(labels) == length(levels) ||
        throw(DimensionMismatch(
            "$(length(labels)) labels for $(length(levels)) levels"))

    names = state_names(model)
    gname = glucose_state(model)
    gi    = findfirst(==(gname), names)
    free  = [s for s in names if s != gname]

    uu = u === nothing ? zeros(length(control_input_names(model))) : collect(float.(u))
    dd = d === nothing ? zeros(length(disturbance_input_names(model))) : collect(float.(d))

    x_nom = collect(float.(nominal_state(model)))
    obs   = glucose_observable(model)
    # The requested level is a CONCENTRATION and the pinned quantity is a
    # STATE, and for Hovorka those differ by V_G. Rescale through the
    # observable at the nominal point rather than assuming they coincide:
    # pinning Q1 = 14 because 14 mmol/L was asked for is a factor-of-V_G
    # error that produces a perfectly plausible-looking linearization.
    g_nom = observable_value(model, obs, x_nom)
    x_per_g = g_nom == 0 ? 1.0 : x_nom[gi] / g_nom

    pts = OperatingPoint[]
    for (k, lvl) in pairs(levels)
        x = copy(x_nom)
        x[gi] = Float64(lvl) * x_per_g
        xe, ok, res = find_equilibrium(model, x, uu, dd, 0.0;
                                        free_states = free, atol = atol)
        ok || @warn("operating point did not converge; returned anyway so the " *
                    "point count and hence the schedule are unchanged",
                    model = nameof(typeof(model)), level = lvl, residual = res)
        lab = labels === nothing ? Symbol("g", replace(string(round(Float64(lvl);
                digits = 1)), "." => "_")) : labels[k]
        push!(pts, OperatingPoint(lab, xe, uu, dd, 0.0))
    end
    return pts
end

function default_operating_points(model::AbstractModel, n::Int)
    n >= 1 || throw(ArgumentError("need at least one operating point, got $n"))
    n == 1 && return default_operating_points(model)
    throw(ArgumentError("""
        No method chooses $n operating points for $(typeof(model)); only the single
        nominal point is defined generically. Where a model's operating points should sit
        is a modelling decision — define
            default_operating_points(m::$(typeof(model)), n::Int)
        or pass explicit points:
            build_linearization(model; points = [OperatingPoint(:low, x_low), ...])
        """))
end

"""
    nominal_state(model) -> Vector{Float64}

A representative state for the model, used as the single default operating
point. Generic fallback is the model's declared `state_scales`, which are
order-of-magnitude physiological sizes and therefore a defensible stand-in
for "a typical state" — but only that. Override per model when a real
nominal is known.
"""
function nominal_state(model::AbstractModel)
    sc = state_scales(model)
    isempty(sc) && throw(ArgumentError(
        "no nominal_state for $(typeof(model)) and no state_scales to fall back on. " *
        "Define nominal_state(m::$(typeof(model))) or pass explicit operating points."))
    return [sc[s] for s in state_names(model)]
end

"""
    LinearizedModel

A model linearized about one or more `OperatingPoint`s, produced BEFORE a
simulation runs.

At point `i` the dynamics are approximated as

    ẋ ≈ f0[i] + A[i]·(x - x_op[i]) + B[i]·(u - u_op[i])

with `A = ∂f/∂x` and `B = ∂f/∂u` evaluated there. `f0` is retained because
an operating point is generally NOT an equilibrium — dropping it silently
assumes `f(x_op, u_op) = 0`, which for a glucose model under a meal is
plainly false.

`Ad`/`Bd` hold the DISCRETE-time equivalents at the sample period the
artifact was built for, so a linear controller or a Kalman filter consumes
matrices rather than re-deriving them per tick.

This is an `AbstractModel`, so `advance` works and it can be handed to
anything expecting a model — including as an estimator's design model.
"""
struct LinearizedModel{M<:AbstractModel,S} <: AbstractModel
    source::M
    points::Vector{OperatingPoint}
    A::Vector{Matrix{Float64}}
    B::Vector{Matrix{Float64}}
    f0::Vector{Vector{Float64}}
    Ad::Vector{Matrix{Float64}}
    Bd::Vector{Matrix{Float64}}
    dt::Float64
    selector::S
end

"""
    nearest_scaled_point(lm, x, t) -> Int

Default point selector: nearest operating point in SCALED state space.

Scaling by `state_scales` matters — without it a state of order 1e2
dominates the distance and a state of order 1e-3 never influences the
choice, so the selector would effectively ignore the insulin-action states
that determine the local dynamics.

Returns 1 immediately for a single-point artifact, which is the common
case and avoids computing a distance that cannot change the answer.
"""
function nearest_scaled_point(lm::LinearizedModel, x::AbstractVector{<:Real}, t::Real)
    length(lm.points) == 1 && return 1
    sc = state_scales(lm.source)
    names = state_names(lm.source)
    w = isempty(sc) ? ones(length(names)) : [sc[s] for s in names]
    best, bestd = 1, Inf
    for (i, p) in pairs(lm.points)
        dsq = 0.0
        @inbounds for j in eachindex(x)
            dsq += ((x[j] - p.x[j]) / w[j])^2
        end
        dsq < bestd && (bestd = dsq; best = i)
    end
    return best
end

"""
    build_linearization(model; points, n_points, dt, selector, method) -> LinearizedModel

Build a linearization artifact.

NAMED `build_linearization`, NOT `linearize`: ModelingToolkit exports its own
`linearize`, and this package `using`s MTK, so exporting a second one makes
the name ambiguous in any scope that has both — `UndefVarError: linearize not
defined` with a hint about two modules exporting different bindings. The same
namespace hazard is why this package deliberately does not `using
ControlSystems` (see the note at the top of InsulinGlucoseControl.jl).
`build_` also says the truth: this constructs an artifact, it does not
perform an action on the model.

  `points`    explicit `Vector{OperatingPoint}`. Takes precedence.
  `n_points`  how many points to request from `default_operating_points`.
              User-dictated; the model supplies the defaults.
  `dt`        sample period the discrete matrices are built for.
  `selector`  runtime point selection, `(lm, x, t) -> Int`.
  `method`    `:expm` (default) or `:euler` for discretization.

`B` is obtained by central differences of the continuous RHS in the input.
`A` comes from `linearize_model` where the model provides it — which for a
`BakedModel` is the generated analytic `J!`, i.e. the concrete payoff of
baking: exact online linearization with no symbolic stack present.
"""
function build_linearization(model::AbstractModel;
                    # Any iterable of OperatingPoint. Was Vector{OperatingPoint},
                    # which rejected the natural `map(...)` over a tuple of
                    # glucose levels with a TypeError that named the kwarg but
                    # not the cause.
                    points = nothing,
                    n_points::Union{Nothing,Int} = nothing,
                    dt::Real = 5.0,
                    selector = nearest_scaled_point,
                    method::Symbol = :expm)
    method in (:expm, :euler) || throw(ArgumentError(
        "method must be :expm or :euler, got :$method"))

    pts = if points !== nothing
        isempty(points) && throw(ArgumentError("`points` is empty"))
        pv = collect(OperatingPoint, points)
        pv
    elseif n_points !== nothing
        default_operating_points(model, n_points)
    else
        default_operating_points(model)
    end

    nu = length(control_input_names(model))
    nd = length(disturbance_input_names(model))
    nx = length(state_names(model))

    As, Bs, f0s, Ads, Bds = Matrix{Float64}[], Matrix{Float64}[], Vector{Float64}[],
                            Matrix{Float64}[], Matrix{Float64}[]
    for p in pts
        length(p.x) == nx || throw(DimensionMismatch(
            "operating point :$(p.label) has $(length(p.x)) state values but " *
            "$(typeof(model)) has $nx states $(state_names(model))"))
        u_op = isempty(p.u) ? zeros(nu) : p.u
        d_op = isempty(p.d) ? zeros(nd) : p.d
        length(u_op) == nu || throw(DimensionMismatch(
            "operating point :$(p.label) has $(length(u_op)) control input(s), model has $nu"))

        A = Matrix{Float64}(linearize_model(model, p.x, u_op, d_op, p.t))
        f0 = continuous_rhs(model, p.x, u_op, d_op, p.t)

        B = Matrix{Float64}(undef, nx, nu)
        for j in 1:nu
            h = max(1e-6, 1e-6 * max(abs(u_op[j]), 1.0))
            up, um = copy(u_op), copy(u_op)
            up[j] += h; um[j] -= h
            B[:, j] = (continuous_rhs(model, p.x, up, d_op, p.t) .-
                       continuous_rhs(model, p.x, um, d_op, p.t)) ./ (2h)
        end

        Ad, Bd = _discretize(A, B, Float64(dt), method)
        push!(As, A); push!(Bs, B); push!(f0s, f0); push!(Ads, Ad); push!(Bds, Bd)
    end
    return LinearizedModel(model, pts, As, Bs, f0s, Ads, Bds, Float64(dt), selector)
end

"""
    _discretize(A, B, dt, method) -> (Ad, Bd)

`:expm` uses the exact matrix exponential of the augmented system, which is
the correct zero-order-hold discretization. `:euler` is the first-order
approximation and is offered because it is what a hand-derived
implementation usually does — having both makes the difference measurable
rather than assumed.
"""
function _discretize(A::Matrix{Float64}, B::Matrix{Float64}, dt::Float64, method::Symbol)
    n, m = size(A, 1), size(B, 2)
    if method === :euler
        return Matrix{Float64}(LinearAlgebra.I, n, n) .+ dt .* A, dt .* B
    end
    M = zeros(n + m, n + m)
    M[1:n, 1:n] = A .* dt
    M[1:n, n+1:end] = B .* dt
    E = exp(M)
    return E[1:n, 1:n], E[1:n, n+1:end]
end

"""
    continuous_rhs(model, x, u, d, t) -> Vector{Float64}

ẋ at an operating point. `BakedModel` exposes the generated `f!` directly;
everything else is approximated from `advance` over a short step, so this
is not silently restricted to baked models by an implementation detail.
"""
continuous_rhs(m::BakedModel, x, u, d, t) =
    (xx = collect(float.(x)); du = similar(xx); m.f!(du, xx, param_vector(m, u, d), float(t)); du)

function continuous_rhs(m::AbstractModel, x, u, d, t)
    h = 1e-4
    return (advance(m, x, u, d, t, h) .- collect(float.(x))) ./ h
end

# ── AbstractModel interface ──────────────────────────────────────────
state_names(lm::LinearizedModel) = state_names(lm.source)
observable_names(lm::LinearizedModel) = observable_names(lm.source)
observable_value(lm::LinearizedModel, s::Symbol, x::AbstractVector{<:Real}) =
    observable_value(lm.source, s, x)
control_input_names(lm::LinearizedModel) = control_input_names(lm.source)
disturbance_input_names(lm::LinearizedModel) = disturbance_input_names(lm.source)
state_scales(lm::LinearizedModel) = state_scales(lm.source)
source_model(lm::LinearizedModel) = source_model(lm.source)
nonnegative_states(::LinearizedModel) = Symbol[]   # a linear approximation may legitimately leave the domain
is_simulator_capable(::LinearizedModel) = false    # an approximation is never ground truth
is_design_capable(::LinearizedModel) = true

"""
    select_point(lm, x, t) -> Int

Which linearization applies at `(x, t)`, via the artifact's `selector`.
"""
select_point(lm::LinearizedModel, x::AbstractVector{<:Real}, t::Real) = lm.selector(lm, x, t)

"""
    advance(lm::LinearizedModel, x, u, d, t, dt)

One step of the LINEAR dynamics. Uses the precomputed discrete matrices
when `dt` matches what the artifact was built for, and falls back to
discretizing on the spot otherwise rather than silently applying matrices
for the wrong sample period.

`d` is accepted and IGNORED: the disturbance enters only through the
operating point it was linearized at. That is a real limitation of a
linear artifact and is stated here rather than hidden — a meal is exactly
the kind of large excursion a single linearization handles badly, which is
why multiple operating points exist.
"""
function advance(lm::LinearizedModel, x::AbstractVector{<:Real},
                  u::AbstractVector{<:Real}, d::AbstractVector{<:Real},
                  t::Real, dt::Real)
    i = select_point(lm, x, t)
    p = lm.points[i]
    Ad, Bd = if isapprox(float(dt), lm.dt; rtol = 1e-12)
        lm.Ad[i], lm.Bd[i]
    else
        _discretize(lm.A[i], lm.B[i], float(dt), :expm)
    end
    u_op = isempty(p.u) ? zeros(length(u)) : p.u
    δ = collect(float.(x)) .- p.x
    δn = Ad * δ .+ Bd * (collect(float.(u)) .- u_op) .+ float(dt) .* lm.f0[i]
    return p.x .+ δn
end

function Base.show(io::IO, lm::LinearizedModel)
    print(io, "LinearizedModel(", nameof(typeof(lm.source)), ", ",
          length(lm.points), " point(s): ",
          join(String.(getfield.(lm.points, :label)), ", "), ", dt=", lm.dt, ")")
end

# ═════════════════════════════════════════════════════════════════════
# EQUILIBRIUM
# ═════════════════════════════════════════════════════════════════════
#
# A linearization is only as meaningful as the point it is taken about,
# and the affine `f0` term is exactly the measure of how far that point is
# from equilibrium. At a true equilibrium `f0 = 0` and the linear model is
# `ẋ = A·δx + B·δu`; away from one, `f0` is a constant drift the linear
# model carries forever. Neither is wrong, but they are different objects,
# and which one you have should be a reported fact rather than an
# assumption.
#
# So: check, don't assume. `equilibrium_residual` says how far off a point
# is, `is_equilibrium` answers yes/no against a tolerance, and
# `find_equilibrium` solves for a nearby one.

"""
    equilibrium_residual(model, x, u, d, t) -> Float64

`‖f(x, u, d, t)‖₂`, SCALED by `state_scales` so states of wildly different
magnitude contribute comparably.

Scaling matters here for the same reason it did for the UKF covariance:
Hovorka's `Q1` is order 1e2 and `x1` order 1e-3, so an unscaled norm is
dominated by the glucose compartments and would call a point "at
equilibrium" while the insulin-action states were still moving fast.
"""
function equilibrium_residual(model::AbstractModel, x::AbstractVector{<:Real},
                               u::AbstractVector{<:Real}, d::AbstractVector{<:Real},
                               t::Real = 0.0)
    f = continuous_rhs(model, x, u, d, t)
    sc = state_scales(model)
    isempty(sc) && return norm(f)
    w = [sc[s] for s in state_names(model)]
    return norm(f ./ w)
end

"""
    is_equilibrium(model, x, u, d, t; atol) -> Bool

Whether `x` is an equilibrium under the given inputs, to `atol` in scaled
units. `atol` is a RELATIVE rate: 1e-6 means every state is moving at less
than 1e-6 of its own scale per minute.
"""
is_equilibrium(model::AbstractModel, x, u, d, t = 0.0; atol::Real = 1e-6) =
    equilibrium_residual(model, x, u, d, t) <= atol

"""
    find_equilibrium(model, x_guess, u, d, t; free_states, atol, max_iter)
        -> (x_eq, converged, residual)

Newton solve for a nearby equilibrium, using the model's own `A = ∂f/∂x`.

`free_states` names the states allowed to move (default: all). Holding some
fixed is what makes this usable for glucose models: with every state free,
the natural equilibrium of an unforced Hovorka is not the glucose level you
want to linearize about, so you typically pin the glucose compartment and
solve for the rest.

The reported residual is over the FREE states only — see the note in the
body. Returns the iterate ALONG WITH whether it converged and that residual,
rather than throwing — a non-converged result is still informative, and
silently returning a point that is not an equilibrium is exactly the
failure this function exists to prevent. Callers should check the flag.

Uses a pseudo-inverse step, so a singular or rank-deficient Jacobian
degrades to a least-squares move instead of erroring — common when states
are pinned or the model has conserved directions.
"""
function find_equilibrium(model::AbstractModel, x_guess::AbstractVector{<:Real},
                           u::AbstractVector{<:Real}, d::AbstractVector{<:Real},
                           t::Real = 0.0;
                           free_states::Union{Nothing,Vector{Symbol}} = nothing,
                           atol::Real = 1e-8, max_iter::Int = 50)
    names = state_names(model)
    idx = free_states === nothing ? collect(eachindex(names)) :
          map(free_states) do s
              i = findfirst(==(s), names)
              i === nothing && throw(ArgumentError("no state :$s on $(typeof(model))"))
              i
          end

    sc = state_scales(model)
    w = isempty(sc) ? ones(length(names)) : [sc[n] for n in names]

    # RESIDUAL OVER THE FREE BLOCK ONLY. Measuring it over every state makes
    # convergence unachievable whenever anything is pinned: holding Q1 fixed
    # while glucose is genuinely rising means dQ1/dt is never zero, so a
    # whole-state residual reports failure for a solve that did exactly what
    # was asked. The free-block residual is the quantity Newton is actually
    # driving to zero.
    resid(xx) = norm(continuous_rhs(model, xx, u, d, t)[idx] ./ w[idx])

    x = collect(float.(x_guess))
    res = resid(x)
    for _ in 1:max_iter
        res <= atol && return x, true, res
        A = Matrix{Float64}(linearize_model(model, x, u, d, t))
        f = continuous_rhs(model, x, u, d, t)
        δ = pinv(A[idx, idx]) * (-f[idx])
        α = 1.0
        xn = copy(x); xn[idx] .+= δ
        rn = resid(xn)
        # Backtracking: a Newton step that makes things worse is halved
        # rather than accepted, which keeps a poor initial guess from walking
        # the iterate somewhere absurd.
        while rn > res && α > 1e-4
            α /= 2
            xn = copy(x); xn[idx] .+= α .* δ
            rn = resid(xn)
        end
        rn >= res && return x, res <= atol, res      # no further progress
        x, res = xn, rn
    end
    return x, res <= atol, res
end

"""
    equilibrium_report(lm; atol) -> Vector{NamedTuple}

Per-operating-point equilibrium status for a built artifact: label,
scaled residual, and whether it qualifies as an equilibrium.

Reported rather than enforced. Linearizing about a NON-equilibrium point is
a legitimate choice — a post-meal glucose excursion has no equilibrium worth
controlling around — but it should be a stated one, and `f0` is then doing
real work in the prediction rather than being negligible.
"""
function equilibrium_report(lm::LinearizedModel; atol::Real = 1e-6)
    map(enumerate(lm.points)) do (i, p)
        nu = length(control_input_names(lm.source))
        nd = length(disturbance_input_names(lm.source))
        u = isempty(p.u) ? zeros(nu) : p.u
        d = isempty(p.d) ? zeros(nd) : p.d
        r = equilibrium_residual(lm.source, p.x, u, d, p.t)
        (label = p.label, residual = r, is_equilibrium = r <= atol,
         f0_norm = norm(lm.f0[i]))
    end
end

# ═════════════════════════════════════════════════════════════════════
# GAIN SCHEDULING
# ═════════════════════════════════════════════════════════════════════

"""
    GainSchedule(variables, deadband; mode = :stepwise)

How a controller or estimator moves between the operating points of a
`LinearizedModel`.

  `variables` the state(s) whose values decide which point is active. A
              vector, so scheduling can depend on more than glucose —
              e.g. `[:Q1, :x1]` to distinguish "high glucose, no insulin
              on board" from "high glucose, heavily dosed".
  `deadband`  hysteresis width per scheduling variable, in that variable's
              OWN units. One value, or one per variable.
  `mode`      `:stepwise` — switch discretely between linearizations.
              The only mode implemented. Blending/interpolating gains is a
              different control design with different guarantees and is
              deliberately not silently substituted.

## Why the deadband makes selection STATEFUL

Without hysteresis a state sitting near a switching boundary chatters
between two linearizations every tick, and the control signal chatters with
it. A deadband fixes that by requiring the new point to be better by a
margin before switching — which means the choice depends on WHICH POINT WAS
ACTIVE LAST TICK. Selection therefore cannot be a pure function of the
state; it carries memory, and that memory lives in the controller's or
estimator's own state object, following the same
`(config, state, input) -> (output, new_state)` contract as everything
else here.

## The switching rule

Distance to each point is measured in the scheduling variables only,
normalized by their deadbands. The active point is kept unless another is
closer by more than 1 normalized unit — i.e. unless the state has moved a
full deadband past the midpoint between them. Setting `deadband` to zero
recovers plain nearest-point switching with no hysteresis.
"""
struct GainSchedule
    variables::Vector{Symbol}
    deadband::Vector{Float64}
    mode::Symbol
end

"""
    SCHEDULE_MODES

  `:stepwise`        one linearization active at a time, switched with
                     hysteresis. IMPLEMENTED.
  `:linear_blend`    convex combination of the local affine models, weights
                     from a tent kernel over the scheduling variables.
                     IMPLEMENTED.
  `:fuzzy`           Takagi-Sugeno membership functions. STUB.
  `:nonlinear_blend` smooth non-convex weighting (RBF/softmax). STUB.

The two stubs are deliberately not silently mapped onto `:linear_blend`.
They differ only in how WEIGHTS are computed — the blending machinery below
is shared — but a different weight function is a different control design,
and reporting one as the other would be wrong.
"""
const SCHEDULE_MODES = (:stepwise, :linear_blend, :fuzzy, :nonlinear_blend)

function GainSchedule(variables::Vector{Symbol}, deadband; mode::Symbol = :stepwise)
    mode in SCHEDULE_MODES || throw(ArgumentError(
        "mode must be one of $SCHEDULE_MODES, got :$mode"))
    if mode === :fuzzy
        throw(ArgumentError("""
            :fuzzy scheduling is a STUB. What it needs, and why it is not just
            :linear_blend with different numbers: Takagi-Sugeno membership functions
            per scheduling variable (triangular/Gaussian/trapezoidal), a rule base
            mapping membership combinations to operating points, and a defuzzification
            choice. The blending machinery here (`blended_affine`) is reusable as-is —
            only `blend_weights` changes. Implement that method and drop this throw."""))
    elseif mode === :nonlinear_blend
        throw(ArgumentError("""
            :nonlinear_blend is a STUB. Intended shape: smooth non-convex weights
            (radial basis functions, or a softmax over negative squared distance with a
            temperature). Note the guarantee it gives up — a convex combination of
            affine models is affine, so :linear_blend yields a valid LPV model at every
            point; an arbitrary weighting does not. Implement `blend_weights` for this
            mode and drop this throw."""))
    end
    isempty(variables) && throw(ArgumentError("`variables` must name at least one state"))
    db = deadband isa Real ? fill(Float64(deadband), length(variables)) :
         collect(Float64.(deadband))
    length(db) == length(variables) || throw(DimensionMismatch(
        "`deadband` has $(length(db)) entries but `variables` names $(length(variables))"))
    all(>=(0), db) || throw(ArgumentError("deadbands must be non-negative, got $db"))
    return GainSchedule(variables, db, mode)
end

"""
    schedule_indices(lm, sched) -> Vector{Int}

Positions of the scheduling variables in the model's state vector, resolved
by NAME and validated. Computed once rather than per tick.
"""
function schedule_indices(lm::LinearizedModel, sched::GainSchedule)
    names = state_names(lm.source)
    return map(sched.variables) do s
        i = findfirst(==(s), names)
        i === nothing && throw(ArgumentError(
            "scheduling variable :$s is not a state of $(typeof(lm.source)); it has $names"))
        i
    end
end

"""
    scheduled_point(lm, sched, x, prev_idx) -> Int

The active operating point under stepwise gain scheduling with hysteresis.

`prev_idx` is the point active on the previous tick — pass `0` on the first
tick to select purely by proximity with no incumbent.
"""
function scheduled_point(lm::LinearizedModel, sched::GainSchedule,
                          x::AbstractVector{<:Real}, prev_idx::Int)
    length(lm.points) == 1 && return 1
    idx = schedule_indices(lm, sched)
    names = state_names(lm.source)
    sc = state_scales(lm.source)

    # TWO SEPARATE QUANTITIES, and conflating them was a bug worth recording.
    #
    #   w    normalizes DISTANCE so several scheduling variables with
    #        different units are commensurable. Always the state's scale.
    #   thr  the HYSTERESIS THRESHOLD — the deadband, expressed in the same
    #        normalized units.
    #
    # A first version used the deadband itself as `w` and fell back to the
    # state scale when the deadband was zero. That silently made
    # `deadband = 0` mean "hysteresis one full state-scale wide" — the
    # opposite of no hysteresis — and the up/down sweep duly came back
    # path-dependent when it should have been identical.
    w = map(i -> (isempty(sc) ? 1.0 : sc[names[i]]), idx)
    thr = sqrt(sum((sched.deadband[k] / w[k])^2 for k in eachindex(idx)))

    dists = map(lm.points) do p
        sqrt(sum(((x[i] - p.x[i]) / w[k])^2 for (k, i) in enumerate(idx)))
    end
    best = argmin(dists)
    (prev_idx < 1 || prev_idx > length(lm.points)) && return best
    # Keep the incumbent unless the challenger is better by more than the
    # deadband. thr == 0 reduces to plain nearest-point selection.
    return (dists[prev_idx] - dists[best] > thr) ? best : prev_idx
end


"""
    blend_weights(lm, sched, x, prev_idx) -> (w::Vector{Float64}, active::Int)

Weights over the operating points, summing to 1, plus the index of the
dominant one (carried in component state so `:stepwise` hysteresis has its
incumbent, and so a run can report which point led).

`:stepwise` returns a one-hot vector at `scheduled_point`, so blending and
switching go through ONE code path and cannot drift apart.

`:linear_blend` uses a tent kernel `wᵢ ∝ max(0, 1 - dᵢ/Rᵢ)` whose radius
`Rᵢ` is the distance from point `i` to its nearest neighbour. On a 1-D grid
that is exactly linear interpolation between the two bracketing points, and
it adapts to unevenly spaced points without a tuning parameter. If every
weight comes out zero — the state is beyond every tent — it degrades to
one-hot nearest rather than returning a zero vector.

THE DEADBAND IS IGNORED under `:linear_blend`. A deadband debounces
switching; blending does not switch, so there is nothing to debounce.
"""
function blend_weights(lm::LinearizedModel, sched::GainSchedule,
                        x::AbstractVector{<:Real}, prev_idx::Int)
    n = length(lm.points)
    n == 1 && return ([1.0], 1)

    if sched.mode === :stepwise
        i = scheduled_point(lm, sched, x, prev_idx)
        w = zeros(n); w[i] = 1.0
        return (w, i)
    end

    idx = schedule_indices(lm, sched)
    names = state_names(lm.source)
    sc = state_scales(lm.source)
    wnorm = map(i -> (isempty(sc) ? 1.0 : sc[names[i]]), idx)
    pdist(a, b) = sqrt(sum(((a[i] - b[i]) / wnorm[k])^2 for (k, i) in enumerate(idx)))

    dists = map(p -> pdist(x, p.x), lm.points)

    # BLEND RADIUS COMES FROM POINT GEOMETRY, NOT FROM THE DEADBAND.
    #
    # The first version used the deadband as the tent radius, and that made
    # blending a no-op: a 40 mmol deadband against points 100 mmol apart gives
    # tents that never overlap, so every weight vector came out one-hot and
    # `:linear_blend` silently behaved as `:stepwise`. The two modes produced
    # identical weights at every test point, which is how it was caught.
    #
    # Radius per point = distance to its NEAREST NEIGHBOUR. On a 1-D grid this
    # reproduces ordinary linear interpolation between the two bracketing
    # points exactly, and it adapts automatically to unevenly spaced points.
    #
    # The DEADBAND IS IGNORED in blend mode, deliberately: a deadband debounces
    # SWITCHING, and blending does not switch. Carrying it over would imply a
    # hysteresis that does not exist.
    radius = map(eachindex(lm.points)) do i
        others = (pdist(lm.points[i].x, lm.points[j].x) for j in eachindex(lm.points) if j != i)
        r = minimum(others)
        r > 0 ? r : 1.0
    end

    w = [max(0.0, 1.0 - dists[i] / radius[i]) for i in eachindex(lm.points)]
    tot = sum(w)
    if tot <= 0
        i = argmin(dists); w = zeros(n); w[i] = 1.0
        return (w, i)
    end
    w ./= tot
    return (w, argmax(w))
end

"""
    blended_affine(lm, w) -> (A, B, c)

The weighted affine model in ABSOLUTE coordinates: `ẋ ≈ A·x + B·u + c`.

Each local model is `ẋ ≈ f0ᵢ + Aᵢ(x - xᵢ) + Bᵢ(u - uᵢ)`, so the convex
combination expands to

    A = Σ wᵢ Aᵢ ,  B = Σ wᵢ Bᵢ ,  c = Σ wᵢ (f0ᵢ - Aᵢ xᵢ - Bᵢ uᵢ)

Done in absolute coordinates ON PURPOSE. Blending in deviation coordinates
about a single chosen point would be wrong whenever the points differ —
each `Aᵢ` is defined relative to ITS OWN `xᵢ`, and mixing them without
folding the offsets in silently attributes one point's deviation to
another's Jacobian.
"""
function blended_affine(lm::LinearizedModel, w::AbstractVector{<:Real})
    nx = size(lm.A[1], 1); nu = size(lm.B[1], 2)
    A = zeros(nx, nx); B = zeros(nx, nu); c = zeros(nx)
    @inbounds for (i, wi) in pairs(w)
        wi == 0 && continue
        p = lm.points[i]
        u_op = isempty(p.u) ? zeros(nu) : p.u
        A .+= wi .* lm.A[i]
        B .+= wi .* lm.B[i]
        c .+= wi .* (lm.f0[i] .- lm.A[i] * p.x .- lm.B[i] * u_op)
    end
    return A, B, c
end

"""
    discretize_affine(A, B, c, dt) -> (Ad, Bd, cd)

Zero-order-hold discretization of `ẋ = A·x + B·u + c` via one matrix
exponential of the augmented system, treating the constant as an extra
input held at 1.

The blend is discretized HERE rather than by blending the precomputed `Ad`
matrices, because `exp` of a combination is not the combination of `exp`s.
Blending discrete matrices would be cheaper and quietly wrong by an amount
that grows with `dt` — and `dt` here is five minutes.
"""
function discretize_affine(A::Matrix{Float64}, B::Matrix{Float64},
                            c::Vector{Float64}, dt::Float64)
    nx, nu = size(A, 1), size(B, 2)
    M = zeros(nx + nu + 1, nx + nu + 1)
    M[1:nx, 1:nx] = A .* dt
    M[1:nx, nx+1:nx+nu] = B .* dt
    M[1:nx, end] = c .* dt
    E = exp(M)
    return E[1:nx, 1:nx], E[1:nx, nx+1:nx+nu], E[1:nx, end]
end

"""
    scheduled_dynamics(lm, sched, x, prev_idx, dt) -> (Ad, Bd, cd, active)

The discrete affine model in force at `x`, under whichever scheduling mode
`sched` specifies. One entry point for both the controller and the filter,
so a controller/filter pair sharing an artifact and a schedule provably
uses identical matrices.
"""
function scheduled_dynamics(lm::LinearizedModel, sched::Union{GainSchedule,Nothing},
                             x::AbstractVector{<:Real}, prev_idx::Int, dt::Real)
    if sched === nothing || sched.mode === :stepwise
        i = sched === nothing ? select_point(lm, x, 0.0) :
            scheduled_point(lm, sched, x, prev_idx)
        p = lm.points[i]
        nu = size(lm.B[i], 2)
        u_op = isempty(p.u) ? zeros(nu) : p.u
        if isapprox(float(dt), lm.dt; rtol = 1e-9)
            # Precomputed matrices are in DEVIATION form about p.x; fold the
            # offsets in so the caller always receives absolute coordinates.
            Ad, Bd = lm.Ad[i], lm.Bd[i]
            cd = p.x .- Ad * p.x .- Bd * u_op .+ float(dt) .* lm.f0[i]
            return Ad, Bd, cd, i
        end
        A, B, c = blended_affine(lm, [j == i ? 1.0 : 0.0 for j in eachindex(lm.points)])
        Ad, Bd, cd = discretize_affine(A, B, c, float(dt))
        return Ad, Bd, cd, i
    end
    w, active = blend_weights(lm, sched, x, prev_idx)
    A, B, c = blended_affine(lm, w)
    Ad, Bd, cd = discretize_affine(A, B, c, float(dt))
    return Ad, Bd, cd, active
end
