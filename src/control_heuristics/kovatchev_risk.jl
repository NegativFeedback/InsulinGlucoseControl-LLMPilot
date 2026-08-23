# src/control_heuristics/kovatchev_risk.jl
#
# The risk transform and its neutral point:  tex/main.tex [TEX:kovatchev]
#
# Kovatchev risk transform: a nonlinear rescaling of glucose into a
# symmetric "risk space", so that equal risk-space distances correspond to
# equal clinical risk in either direction. In raw glucose units the scale
# is badly asymmetric — the hypoglycemic range is narrow and steep, the
# hyperglycemic range wide and shallow — which is why an unweighted
# quadratic cost around a setpoint systematically under-penalizes lows.
#
# This is COST SHAPING, not a constraint: it reshapes an objective surface
# so a controller "feels" hypoglycemia more steeply. It does not gate or
# override anything. Hard sensor-gated overrides remain out of scope.
#
# ⚠ VERIFY THE COEFFICIENTS AGAINST THE SOURCE BEFORE PUBLISHING.
# The constants below (1.509, 1.084, 5.381) are the standard published
# symmetrization parameters and are defined for glucose in **mg/dL**.
# They are transcribed from memory, not from a checked copy of the paper,
# and a transcription error here would be invisible in results while
# quietly biasing every risk number. Check against Kovatchev et al. and
# the entries in the project bibliography before any number derived from
# this appears in a paper.
# ── LITERATURE ───────────────────────────────────────────────────────
#   [@kovatchevAssessment1998]  the origin of the symmetrizing risk
#                               transform and the LBGI/HBGI indices this
#                               module implements. Cite this for the
#                               transform itself.
#   [@patekModelBased2014]      model-based control in "risk space" — the
#                               precedent for using the transform as
#                               cost-shaping rather than a hard gate,
#                               which is exactly this module's stance
#   [@guerraDynamic2011]        a dynamic risk measure from CGM data
#   [@kovatchevGlycemic2019]    glycemic variability: risk factors and
#                               assessment

const KOVATCHEV_A = 1.509
const KOVATCHEV_B = 1.084
const KOVATCHEV_C = 5.381

"""
    MGDL_PER_MMOL

Glucose unit conversion: 1 mmol/L ≈ 18.0182 mg/dL (molar mass 180.156
g/mol). The model works in mmol/L; the Kovatchev transform is defined in
mg/dL, so conversion happens inside the functions below rather than being
left to the caller — the alternative invites exactly the silent
order-of-magnitude error this constant exists to prevent.
"""
const MGDL_PER_MMOL = 18.0182

"""
    mmol_to_mgdl(g_mmol) -> Float64

Convert glucose from mmol/L (the model's unit) to mg/dL (the unit the
Kovatchev transform and most clinical literature are defined in).
"""
mmol_to_mgdl(g_mmol::Real) = g_mmol * MGDL_PER_MMOL

"""
    mgdl_to_mmol(g_mgdl) -> Float64

Convert glucose from mg/dL to mmol/L. Inverse of `mmol_to_mgdl`.
"""
mgdl_to_mmol(g_mgdl::Real) = g_mgdl / MGDL_PER_MMOL

"""
    risk_symmetrization(g_mmol) -> Float64

The symmetrizing transform `f(BG) = a·((ln BG)^b − c)`, with `BG` in
mg/dL. Negative below the neutral point (~112.5 mg/dL ≈ 6.25 mmol/L),
positive above, and symmetric in risk terms about it.

Throws on non-positive glucose: the logarithm is undefined there, and a
non-positive glucose value means something upstream has already gone
wrong (see the `0/0` note in the model's `F01` branch) — better to surface
that than to return a silent `NaN` that propagates into a cost.
"""
function risk_symmetrization(g_mmol::Real)
    g = mmol_to_mgdl(g_mmol)
    g > 0 || throw(DomainError(g_mmol,
        "Kovatchev risk transform requires positive glucose; got $g_mmol mmol/L"))
    return KOVATCHEV_A * (log(g)^KOVATCHEV_B - KOVATCHEV_C)
end

"""
    risk(g_mmol) -> Float64

Total risk `r(BG) = 10·f(BG)²`. Non-negative, minimized at the neutral
point, and rising steeply toward both extremes — steeply FASTER on the
hypoglycemic side once expressed in glucose units, which is the entire
purpose of the transform.
"""
risk(g_mmol::Real) = 10.0 * risk_symmetrization(g_mmol)^2

"""
    low_risk(g_mmol) -> Float64

Risk attributable to being BELOW the neutral point, and zero otherwise.
Averaged over a trace this gives LBGI (see `lbgi`).
"""
low_risk(g_mmol::Real) = risk_symmetrization(g_mmol) < 0 ? risk(g_mmol) : 0.0

"""
    high_risk(g_mmol) -> Float64

Risk attributable to being ABOVE the neutral point, and zero otherwise —
the converse of `low_risk`. Averaged over a trace this gives HBGI (see
`hbgi`).
"""
high_risk(g_mmol::Real) = risk_symmetrization(g_mmol) > 0 ? risk(g_mmol) : 0.0

"""
    lbgi(trace::SimulationTrace; source = :y) -> Float64

Low Blood Glucose Index: mean `low_risk` across a trace. A standard
summary of hypoglycemic exposure, and a natural complement to
time-below-range, which counts excursions without weighting their
severity.
"""
function lbgi(trace::SimulationTrace; source::Symbol = :y)
    # CONVERTED, NOT RAW. `low_risk` takes mmol/L (see its signature), and
    # this passed `_glucose_series` through untouched, so an mg/dL trace fed
    # mg/dL numbers into an mmol/L transform. Bergman and UVA/Padova are
    # both mg/dL. Measured (one-off 2.4) on one trajectory expressed both
    # ways: LBGI 0.427 in mmol/L against 0.0 in mg/dL — everything looked
    # hyperglycemic, so no sample contributed low risk at all.
    #
    # The guard below is the same trap: `x <= 1.0` is a mmol/L threshold, so
    # on an unconverted mg/dL series it can never fire and the garbage is
    # not even flagged. Converting first makes the guard meaningful again.
    g = to_mmoll(_glucose_series(trace, source), trace_glucose_units(trace))
    # GUARDED AT THE SOURCE. The risk transform takes log(g)^1.084, so any
    # glucose at or below 1 mmol/L gives a negative base raised to a
    # fractional power — a DomainError about complex results, far from the
    # trajectory that caused it. Faithful Hovorka reaches there under
    # sustained insulin (its EGP term is unbounded as published), so this is
    # expected input, not a bug to crash on.
    #
    # Guarded HERE rather than at each call site: `metrics_report` had its
    # own guard and `report_markdown` did not, so the same defect surfaced
    # twice. NaN propagates as "undefined for this trace", and
    # `numeric_metrics` drops it.
    (isempty(g) || any(x -> x <= 1.0, g)) && return NaN
    return sum(low_risk, g) / length(g)
end

"""
    hbgi(trace::SimulationTrace; source = :y) -> Float64

High Blood Glucose Index: mean `high_risk` across a trace — the
hyperglycemic counterpart to `lbgi`.
"""
function hbgi(trace::SimulationTrace; source::Symbol = :y)
    # CONVERTED, NOT RAW — same defect as `lbgi`, opposite direction.
    # Measured (one-off 2.4): HBGI 0.800 in mmol/L against 308.0 in mg/dL,
    # a 385x inflation, because every unconverted sample read as extreme
    # hyperglycemia. See `lbgi` for why the `x <= 1.0` guard did not catch it.
    g = to_mmoll(_glucose_series(trace, source), trace_glucose_units(trace))
    # GUARDED AT THE SOURCE. The risk transform takes log(g)^1.084, so any
    # glucose at or below 1 mmol/L gives a negative base raised to a
    # fractional power — a DomainError about complex results, far from the
    # trajectory that caused it. Faithful Hovorka reaches there under
    # sustained insulin (its EGP term is unbounded as published), so this is
    # expected input, not a bug to crash on.
    #
    # Guarded HERE rather than at each call site: `metrics_report` had its
    # own guard and `report_markdown` did not, so the same defect surfaced
    # twice. NaN propagates as "undefined for this trace", and
    # `numeric_metrics` drops it.
    (isempty(g) || any(x -> x <= 1.0, g)) && return NaN
    return sum(high_risk, g) / length(g)
end

"""
    risk_stage_cost(g_mmol, u, u_weight) -> Float64

A drop-in replacement for `tracking_stage_cost` (control/mpc_common.jl)
that scores glucose in risk space instead of squared distance from a
setpoint. Needs no target: the transform's own neutral point plays that
role.

NOT wired into any controller. Substituting it changes what the
controller optimizes, which is a design decision — see the zone-MPC and
asymmetric-cost discussion in FEATURES.md.
"""
risk_stage_cost(g_mmol::Real, u::Real, u_weight::Real) =
    risk(g_mmol) + u_weight * u^2

"""
    RiskSpaceCost(u_weight = 0.01)

`risk_stage_cost` as a selectable `AbstractStageCost`, so control in risk
space is a construction argument rather than a source edit:

    NMPCController(model, 6, 5.0, 6.0; stage_cost = RiskSpaceCost())

Needs no target — the transform's own neutral point plays that role, which
is why this type has no `target` field while the others do.

Defined here rather than in src/objectives/stage_costs.jl because it wraps
`risk`, which lives in this file. `AbstractStageCost` is available because
src/objectives/ is included first, ahead of everything.

Substituting it still CHANGES WHAT THE CONTROLLER OPTIMIZES, which remains
a design decision — making it selectable removes the source edit, not the
decision.
"""
struct RiskSpaceCost <: AbstractStageCost
    u_weight::Float64
end

RiskSpaceCost(; u_weight::Real = 0.01) = RiskSpaceCost(Float64(u_weight))

(sc::RiskSpaceCost)(g::Real, u::Real) = risk_stage_cost(g, u, sc.u_weight)
