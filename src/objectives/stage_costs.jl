# src/objectives/stage_costs.jl
#
# Pluggable MPC stage costs. Same philosophy as objective_functions.jl —
# comparable callable structs rather than one hardcoded formula, because
# comparing cost FORMS is a research question, not an implementation
# detail.
#
# ── WHY THIS IS NOT `AbstractObjectiveFunction` ──────────────────────
#
# The obvious move is to reuse the trace-level objective type for MPC.
# That would not work, and the reason is worth stating so nobody
# "simplifies" it back later.
#
# `AbstractObjectiveFunction` scores a `Dict{Symbol,Float64}` of AGGREGATE
# metrics — time-in-range, time-above, time-below. Those are counting
# fractions over a completed trace: piecewise constant in the decision
# variables, with zero gradient almost everywhere and flat plateaus
# separated by discontinuous jumps. That is acceptable for an outer tuning
# loop searching a handful of scalars with Nelder-Mead. It is unusable as
# an inner MPC cost, where the optimizer needs a response to an
# infinitesimal change in `u`.
#
# So the split is by SMOOTHNESS CONTRACT, not by convenience:
#
#   AbstractObjectiveFunction  aggregate metrics -> scalar. Outer loop.
#                              May be non-smooth, non-differentiable.
#   AbstractStageCost          (g, u) -> scalar, per horizon step. Inner
#                              loop. MUST be smooth enough to optimize.
#
# They share the design pattern and the "lower is better" convention, and
# both live here because both are consumed by several categories. They are
# not interchangeable.
#
# ── SIGNATURE ────────────────────────────────────────────────────────
#
#   (sc::AbstractStageCost)(g::Real, u::Real) -> Real
#
# `::Real` rather than `::Float64` deliberately: the MPC cost is exactly
# the path a forward-mode AD switch has to differentiate, so it must admit
# `ForwardDiff.Dual`. Annotating it `::Float64` here would reintroduce the
# blocker that already exists elsewhere in the package.
#
# Each cost owns its own parameters (target, weights). That is the point —
# previously `target_glucose`, `Q_cost` and `R_cost` were controller
# fields threaded into a hardcoded function, so the cost FORM could not be
# changed without editing the controller's source.
#
# ── LITERATURE ───────────────────────────────────────────────────────
#   [@grosmanMultiZoneMPC2011], [@leeDesign2014], [@shiAdaptive2019a]
#       zone control — the AP literature's more common choice than
#       setpoint tracking
#   [@rebelloMixed2017]
#       asymmetric costs penalizing hypoglycemia more steeply
#   [@kovatchevAssessment1998], [@patekModelBased2014]
#       control in risk space; see RiskSpaceCost in
#       control_heuristics/kovatchev_risk.jl

"""
    AbstractStageCost

Supertype for MPC stage costs. Concrete subtypes are callable as
`sc(g, u)` where `g` is predicted glucose (mmol/L) at a horizon step and
`u` the control applied over that step.

CONVENTION: LOWER IS BETTER, matching `AbstractObjectiveFunction`.

CONTRACT: implementations must be smooth enough for the MPC solver.
Counting metrics and hard indicator functions belong in
`AbstractObjectiveFunction`, not here — see this file's header.
"""
abstract type AbstractStageCost end

"""
    QuadraticTracking(target, Q_cost, R_cost)

Quadratic setpoint tracking: `Q*(g - target)^2 + R*u^2`.

The package default, and behaviourally identical to the previous
hardcoded `tracking_stage_cost`. Symmetric about `target`, which is its
main weakness clinically — hypoglycemia and hyperglycemia of equal
magnitude score equally, which is not how the risk behaves.
"""
struct QuadraticTracking <: AbstractStageCost
    target::Float64
    Q_cost::Float64
    R_cost::Float64
end

QuadraticTracking(target::Real; Q_cost::Real = 1.0, R_cost::Real = 0.01) =
    QuadraticTracking(Float64(target), Float64(Q_cost), Float64(R_cost))

(sc::QuadraticTracking)(g::Real, u::Real) =
    sc.Q_cost * (g - sc.target)^2 + sc.R_cost * u^2

"""
    AsymmetricQuadratic(target, Q_hypo, Q_hyper, R_cost)

Quadratic either side of `target`, with different weights below and above.
`Q_hypo > Q_hyper` encodes the clinical asymmetry — a given excursion
below target is worse than the same excursion above.

Smooth in value and first derivative at `target` (both branches vanish
quadratically there), so it is safe for a gradient-based solver despite
the branch.
"""
struct AsymmetricQuadratic <: AbstractStageCost
    target::Float64
    Q_hypo::Float64
    Q_hyper::Float64
    R_cost::Float64
end

AsymmetricQuadratic(target::Real; Q_hypo::Real = 10.0, Q_hyper::Real = 1.0,
                     R_cost::Real = 0.01) =
    AsymmetricQuadratic(Float64(target), Float64(Q_hypo), Float64(Q_hyper), Float64(R_cost))

function (sc::AsymmetricQuadratic)(g::Real, u::Real)
    e = g - sc.target
    w = e < zero(e) ? sc.Q_hypo : sc.Q_hyper
    return w * e^2 + sc.R_cost * u^2
end

"""
    ZoneCost(lo, hi, Q_below, Q_above, R_cost)

Zone control: zero glucose cost inside `[lo, hi]`, quadratic penalty on
the distance outside it. Closer to what the AP literature actually uses
than setpoint tracking, because there is no clinical reason to spend
control effort moving from 5.5 to 6.0 mmol/L.

Smooth in value and first derivative at both zone edges. NOTE the flat
interior: inside the zone the glucose gradient is exactly zero, so the
control-effort term is the only thing shaping `u` there. That is the
intended behaviour, but it does mean the solver has nothing to descend on
for an in-zone prediction — expect the optimum to be driven by `R_cost`
and the constraint set rather than by tracking.
"""
struct ZoneCost <: AbstractStageCost
    lo::Float64
    hi::Float64
    Q_below::Float64
    Q_above::Float64
    R_cost::Float64
end

function ZoneCost(lo::Real, hi::Real; Q_below::Real = 10.0, Q_above::Real = 1.0,
                   R_cost::Real = 0.01)
    lo < hi || throw(ArgumentError("ZoneCost needs lo < hi, got lo=$lo hi=$hi"))
    ZoneCost(Float64(lo), Float64(hi), Float64(Q_below), Float64(Q_above), Float64(R_cost))
end

function (sc::ZoneCost)(g::Real, u::Real)
    gl = if g < sc.lo
        sc.Q_below * (sc.lo - g)^2
    elseif g > sc.hi
        sc.Q_above * (g - sc.hi)^2
    else
        zero(g)
    end
    return gl + sc.R_cost * u^2
end
