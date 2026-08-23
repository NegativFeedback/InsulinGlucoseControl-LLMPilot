# src/objectives/objective_functions.jl
#
# The objective ALGEBRA: pluggable scalarizations of a metrics dict.
#
# ── WHY THIS IS ITS OWN DIRECTORY, NOT UNDER metrics/ OR tuning/ ─────
#
# It has multiple independent consumers — the tuning optimizer, the batch
# runner, results reporting, and (intended) MPC stage costs. Filing it
# under any one of them would make the other three depend on a directory
# named for a sibling, which is how a shared vocabulary gets mistaken for
# one consumer's private helper.
#
# There is also a hard ordering reason. Everything here depends on nothing
# but `Dict{Symbol,Float64}` — no SimulationTrace, no metrics functions, no
# model. That means it can be included FIRST, before control/. It has to
# be: MPC cannot reference `AbstractObjectiveFunction` as a stage cost if
# the type is defined seventeen includes later, which is where the old
# metrics/objective_functions.jl sat.
#
# `trace_metrics` used to live here and does NOT belong: it consumes a
# SimulationTrace and calls control_metrics functions, so it cannot be
# included this early. It now lives in metrics/trace_metrics.jl. That also
# restores this file's own stated contract — "Nothing here recomputes a
# metric from a SimulationTrace" — which the old file's last function
# violated.

# src/objectives/objective_functions.jl
#
# Composite objective functions: scalarize a SET of already-computed
# metrics (overshoot, TAR/TBR/TIR, rise time, settling time — see
# control_metrics.jl) into a single score. Deliberately a SEPARATE
# concern from computing the individual metrics themselves — this file
# only combines values that control_metrics.jl already produced, mirroring
# the metrics/visualization split established elsewhere in this repo.
#
# DISTINCT from control_heuristics/kovatchev_risk.jl: that's a
# PER-TIMESTEP cost-shaping term inside a control law; this is a SUMMARY
# scalar computed once over a whole trace's metrics, for scoring/
# comparing/tuning after the fact. Related intuition (asymmetric
# penalties for hypo- vs. hyperglycemia), not the same object — don't
# conflate them.
#
# CONNECTION to dual control (not just a standalone nice-to-have):
# DualController's minmax selection rule (dual_control/minmax_selection.jl)
# needs SOME scalar to minimize over worst-case candidates. Whatever
# scalarization gets designed here is a plausible candidate for that
# role rather than something dual control would need to invent separately
# — worth keeping in sync with that file as both develop.
#
# TRACTABILITY, discussed and worth recording: the waveform library is
# PRECOMPUTED AND DISCRETE (chosen specifically to avoid expensive online
# optimization — POMDP was ruled out on the same timeline grounds).
# Minmax selection over a discrete library is "evaluate the objective at
# each of N candidates, take the worst" — so tractability pressure falls
# on PER-EVALUATION cost, not on convexity/smoothness the way it would
# for continuous optimization. `LinearWeightedObjective` is the safest,
# cheapest default (a dot product); `ChebyshevObjective` is nearly as
# cheap (one extra `max` reduction) and is arguably a better
# philosophical match for a minmax rule, since it's already
# worst-case-flavored at the per-metric level — nested minmax-of-max is
# non-smooth, which matters for continuous optimization but is harmless
# for discrete evaluation. `ProductObjective`/`FittedObjective`'s
# tractability problem isn't computational cost, it's data
# (`FittedObjective` needs labels that don't exist yet) or defensibility
# to a reviewer (`ProductObjective`). Current recommendation: linear as
# the MVP default, Chebyshev as the cheap alternative worth prototyping
# alongside it — not decided/settled, a recommendation only.
#
# Structured as pluggable, comparable TYPES (not one hardcoded formula)
# since comparing objective-function FORMS against each other is the
# actual research question, per the established config/callable-struct
# pattern used throughout this repo.

"""
    AbstractObjectiveFunction

Supertype for composite scoring functions. A concrete objective is
callable as `obj(metrics)` where `metrics::Dict{Symbol,Float64}` holds
already-computed metric values (from control_metrics.jl). Nothing here
recomputes a metric from a `SimulationTrace`.

CONVENTION: LOWER IS BETTER. Every objective returns a cost, so any
optimizer minimizes without a sign flip. Metrics where higher is better
(time-in-range) must be entered as a badness — e.g. `1 - TIR` — by
whoever assembles the dict. This is deliberately not automated: guessing
each metric's polarity would silently invert scores.
"""
abstract type AbstractObjectiveFunction end

"""
    LinearWeightedObjective <: AbstractObjectiveFunction

`score = Σ wᵢ · metricᵢ`. The naive baseline, and the right default for
the dual-control minmax rule on tractability grounds.

Its weakness is worth stating because it motivates the alternatives: a
linear sum lets any dimension freely compensate for any other, so a
controller with excellent time-in-range and dangerous hypoglycemia can
score identically to a merely-mediocre one.
"""
struct LinearWeightedObjective <: AbstractObjectiveFunction
    weights::Dict{Symbol,Float64}
end

function (o::LinearWeightedObjective)(metrics::Dict{Symbol,Float64})
    return sum(w * _fetch(metrics, k) for (k, w) in o.weights; init = 0.0)
end

"""
    AsymmetricPenaltyObjective <: AbstractObjectiveFunction

Per-metric quadratic penalty about a target, with SEPARATE weights for
deviation below and above it:

    score = Σ  w_below·(target − m)²   if m < target
               w_above·(m − target)²   if m > target

`specs` maps each metric to `(target, weight_below, weight_above)`.

This is the summary-level analogue of the Kovatchev risk transform's
asymmetry, and the natural place to encode that hypoglycemia is worse
than hyperglycemia at equal distance from target. The specific weights
are a clinical judgement and are entirely yours — nothing here supplies
defaults.
"""
struct AsymmetricPenaltyObjective <: AbstractObjectiveFunction
    specs::Dict{Symbol,Tuple{Float64,Float64,Float64}}
end

function (o::AsymmetricPenaltyObjective)(metrics::Dict{Symbol,Float64})
    total = 0.0
    for (k, (target, w_lo, w_hi)) in o.specs
        m = _fetch(metrics, k)
        total += m < target ? w_lo * (target - m)^2 : w_hi * (m - target)^2
    end
    return total
end

"""
    ProductObjective <: AbstractObjectiveFunction

`score = Π (1 + wᵢ·metricᵢ) − 1`, i.e. multiplicative rather than
additive combination — a "weakest link" score in which one badly-failed
dimension inflates the product and cannot be bought back by others being
good, unlike a sum.

Requires every entered metric to be non-negative (a badness), or the
product can change sign and the ordering becomes meaningless. This is
checked rather than assumed.
"""
struct ProductObjective <: AbstractObjectiveFunction
    weights::Dict{Symbol,Float64}
end

function (o::ProductObjective)(metrics::Dict{Symbol,Float64})
    acc = 1.0
    for (k, w) in o.weights
        m = _fetch(metrics, k)
        m >= 0 || throw(ArgumentError(
            "ProductObjective requires non-negative metrics (badness convention); " *
            "metric $k is $m. Enter e.g. `1 - TIR` rather than `TIR`."))
        acc *= (1 + w * m)
    end
    return acc - 1
end

"""
    ChebyshevObjective <: AbstractObjectiveFunction

`score = maxᵢ wᵢ·|metricᵢ − targetᵢ|` — worst-case weighted deviation
rather than a sum.

This is the candidate most directly reusable by `DualController`'s minmax
selection rule: it is already worst-case-flavored, so using it there
makes the scalarization worst-case at both levels. The resulting
objective is non-smooth, which is irrelevant for selection over a
discrete precomputed library but would matter for continuous
optimization.
"""
struct ChebyshevObjective <: AbstractObjectiveFunction
    weights::Dict{Symbol,Float64}
    targets::Dict{Symbol,Float64}
end

ChebyshevObjective(weights::Dict{Symbol,Float64}) =
    ChebyshevObjective(weights, Dict(k => 0.0 for k in keys(weights)))

function (o::ChebyshevObjective)(metrics::Dict{Symbol,Float64})
    worst = 0.0
    for (k, w) in o.weights
        dev = w * abs(_fetch(metrics, k) - get(o.targets, k, 0.0))
        worst = max(worst, dev)
    end
    return worst
end

"""
    FittedObjective <: AbstractObjectiveFunction

NOT IMPLEMENTED — and deliberately so. The idea is to fit the objective's
SHAPE against labelled trace quality (clinician ratings, or a validated
proxy) rather than hand-picking a form. That requires a labelled dataset
that does not exist in this project, and inventing a surrogate label
would defeat the entire purpose of the exercise.

Left as a marked placeholder rather than a fabricated implementation.
"""
struct FittedObjective <: AbstractObjectiveFunction end

(::FittedObjective)(::Dict{Symbol,Float64}) = error(
    "FittedObjective is not implemented: it requires labelled trace-quality data " *
    "that does not exist yet. Use LinearWeightedObjective or AsymmetricPenaltyObjective.")

function _fetch(metrics::Dict{Symbol,Float64}, k::Symbol)
    haskey(metrics, k) || throw(KeyError(
        "objective references metric :$k, which is not in the supplied metrics dict " *
        "(has: $(sort(collect(keys(metrics)))))"))
    return metrics[k]
end
