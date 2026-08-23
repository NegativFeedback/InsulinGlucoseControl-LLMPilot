# src/dual_control/minmax_selection.jl
#
# IMPLEMENTED (2026-08-03) as greedy VALUE-OF-INFORMATION selection, NOT
# as the minmax this file is named for. Same loop shape — enumerate the
# library, score each option, pick one — so swapping in a minmax over an
# ensemble is a change to the reward, not to the machinery around it.
# The reward is already pluggable (`AbstractProbeReward`), which is where
# that swap goes. (POMDP formulation explicitly ruled out in favour of
# selection, on timeline grounds.)

# ── LITERATURE (canonical sources for the manual refactor) ───────────
#   [@heirungDual2017a]     dual adaptive MPC — the closest published
#                           formulation to online selection under a
#                           dual objective
#   [@bayardImplicit2010]   implicit dual control via particle filtering
#                           and forward dynamic programming; relevant
#                           precedent for selection over a finite set
#                           rather than solving the full dual problem
#   [@mayneRobust2005]      the minmax/tube robustness machinery
#
#   [@boirouxEnsemble2016]  ensemble NMPC in an AP — propagating a set of
#                           model realisations through a horizon, which is
#                           mechanically what selection here evaluates
#
# NOT YET IN refs.bib:
#   Kouvaritakis & Cannon (Springer 2016) — textbook treatment of minmax
#   vs stochastic formulations in one place. No @book entries exist in
#   refs.bib yet.
# ═════════════════════════════════════════════════════════════════════
# IMPLEMENTATION — VALUE-OF-INFORMATION SELECTION
# ═════════════════════════════════════════════════════════════════════
#
# NOT MINMAX, despite this file's name. The documented intent above is a
# minmax over model realisations; what is implemented is a greedy
# value-of-information selection over the library. It is a stand-in that
# exercises the same interfaces — enumerate the library, score each option,
# pick one — so swapping the score for a minmax over an ensemble is a change
# to `score_option`, not to the loop around it.
#
# The score is
#
#     objective = reward - lambda * cost
#
#   REWARD  the information value of the states this waveform is pretended
#           to inform: sum over those states of AGE x VALUE. Age is ticks
#           since that state was last informed; value is a per-state scalar
#           the user supplies. This is a stand-in for a real posterior
#           variance reduction — it says "this state is stale and it matters"
#           without any claim that the probe would actually reduce its
#           variance.
#
#   COST    the DESIGN MODEL'S predicted deviation of the output from what
#           it would have done unprobed, summed over the probe horizon. This
#           is the "cost against changing the output": probing is only worth
#           it if the predicted disruption to glucose is small relative to
#           the information gained.
#
# Both halves are computed against the design model, so neither uses
# information the controller would not have at run time.

"""
    InformationValue(values; horizon_discount = 1.0)

Per-state value scalars for the VoI reward, ordered by the model's
`state_names` — the same positional-by-name discipline used everywhere else.

`values[i]` is how much it is worth knowing state `i` accurately. A state
with value 0 is never worth probing for.
"""
struct InformationValue
    values::Vector{Float64}
end

function InformationValue(model::AbstractModel, values::AbstractDict{Symbol,<:Real})
    names = state_names(model)
    v = map(names) do s
        haskey(values, s) || throw(ArgumentError(
            "no information value for state :$s; supply one for every state of " *
            "$(typeof(model)) ($(names)) — a missing entry would silently read as " *
            "\"never worth probing for\", which is a decision, not a default."))
        Float64(values[s])
    end
    all(>=(0), v) || throw(ArgumentError("information values must be non-negative, got $v"))
    return InformationValue(v)
end

"""
    information_reward(lib, w, scale, age, iv, names) -> Float64

`sum over informed states of age x value`, times a diminishing-returns factor
in the scale.

`sqrt(scale)` rather than `scale`: information gain is conventionally
concave in excitation amplitude — doubling a probe does not double what is
learned — and a linear factor would make the largest scale win almost
always, which would make the scale grid decorative. The exact shape is a
stand-in, like everything else here.
"""
function information_reward(w::ProbeWaveform, scale::Int, age::Vector{Float64},
                             iv::InformationValue, names::Vector{Symbol})
    w.label === PASSTHROUGH_LABEL && return 0.0
    total = 0.0
    for s in w.informs
        i = findfirst(==(s), names)
        i === nothing && continue
        total += age[i] * iv.values[i]
    end
    return total * sqrt(scale)
end

"""
    output_deviation_cost(model, lib, w, scale, x, u_nom, d, t, dt, observable)
        -> Float64

How far the DESIGN MODEL predicts the output will move if this probe is
applied, relative to the same rollout without it. Summed absolute deviation
over the probe horizon.

Two rollouts per option, so a library of `n` options costs `2n` rollouts per
tick. That is affordable only because the baked path advances in
microseconds — on the live symbolic path this loop would be the single most
expensive thing in the package.
"""
function output_deviation_cost(model::AbstractModel, lib::WaveformLibrary,
                                w::ProbeWaveform, scale::Int,
                                x::Vector{Float64}, u_nom::Float64,
                                d::AbstractVector{<:Real}, t::Real, dt::Real,
                                observable::Symbol, u_max::Float64)
    w.label === PASSTHROUGH_LABEL && return 0.0
    xn = x; xp = x; total = 0.0; tk = float(t)
    for k in 1:length(w.shape)
        up = clamp(u_nom + probe_amplitude(lib, w, scale, k), 0.0, u_max)
        xn = advance(model, xn, [u_nom], d, tk, dt)
        xp = advance(model, xp, [up],    d, tk, dt)
        total += abs(observable_value(model, observable, xp) -
                     observable_value(model, observable, xn))
        tk += dt
    end
    return total
end

# ═════════════════════════════════════════════════════════════════════
# PLUGGABLE PROBE REWARD
# ═════════════════════════════════════════════════════════════════════
#
# The reward is the part of dual control most worth swapping, so it is a
# type rather than a hardcoded formula. Both options stay available: VoI is
# what every measurement in this project so far was taken with, and removing
# it would invalidate those comparisons.

"""
    AbstractProbeReward

How much a candidate probe is worth. Implement `probe_reward(r, ctx)` where
`ctx` carries everything a reward might need.
"""
abstract type AbstractProbeReward end

"""
    ProbeContext

Everything a reward function may consult, so `probe_reward` has ONE
signature regardless of what a given reward actually uses. VoI reads `age`
and ignores the model; FIM reads the model and ignores `age`.
"""
struct ProbeContext{M<:AbstractModel}
    model::M
    waveform::ProbeWaveform
    scale::Int
    library::WaveformLibrary
    x::Vector{Float64}
    u_nom::Float64
    d::Vector{Float64}
    t::Float64
    dt::Float64
    age::Vector{Float64}
    names::Vector{Symbol}
end

"""
    ValueOfInformationReward(iv)

`sum over informed states of age x value`, scaled by `sqrt(scale)`.

A STAND-IN for a real posterior variance reduction: it says "this state is
stale and it matters" without any claim that the probe would actually
reduce its variance. Retained as an option because it is cheap — no
sensitivity propagation — and because every dual-control measurement taken
in this project so far used it.
"""
struct ValueOfInformationReward <: AbstractProbeReward
    iv::InformationValue
end

"""
    probe_reward(r::AbstractProbeReward, ctx) -> Float64

Score a candidate probe under reward `r`. Dispatched so value-of-information
and Fisher-information rewards are interchangeable; they are not nested, so
neither can be recovered from the other by parameter choice.
"""
probe_reward(r::ValueOfInformationReward, c::ProbeContext) =
    information_reward(c.waveform, c.scale, c.age, r.iv, c.names)

"""
    FisherInformationReward(params; criterion = :d, H = nothing, Rinv = nothing)

D- or A-optimal Fisher information gain from the probe, relative to the
same horizon unprobed.

`params` names the parameters the probe is meant to inform — a SUBSET, not
all of them, because a FIM over every parameter is singular for any probe
short enough to be affordable and the criterion then reports nothing.

This is the real information measure the VoI reward stands in for. It is
also genuinely more expensive: two sensitivity rollouts per option, each
evaluating the baked `J!` and `Jp!` at every step.

## What it still assumes

The measurement Jacobian `H` and noise `Rinv` are constant over the horizon
(exact for a linear observable), the initial state is known (`S₀ = 0`), and
the sensitivity integrates by Euler while the state uses RK4. Each is
stated at its definition in oed_fim.jl. None is fixed by having a FIM
rather than an age counter — moving from VoI to FIM changes WHAT is
measured, not how carefully.
"""
struct FisherInformationReward <: AbstractProbeReward
    params::Vector{Symbol}
    criterion::Symbol
    H::Union{Matrix{Float64},Nothing}
    Rinv::Union{Matrix{Float64},Nothing}
end

function FisherInformationReward(params::Vector{Symbol}; criterion::Symbol = :d,
                                  H = nothing, Rinv = nothing)
    criterion in (:d, :a) || throw(ArgumentError(
        "criterion must be :d (log det, reparameterization-invariant) or :a " *
        "(-tr(inv), average variance but units-dependent); got :$criterion"))
    isempty(params) && throw(ArgumentError(
        "`params` is empty. A FIM over no parameters carries no information; name the " *
        "parameters the probe is meant to inform."))
    return FisherInformationReward(params, criterion,
                                    H === nothing ? nothing : Matrix{Float64}(H),
                                    Rinv === nothing ? nothing : Matrix{Float64}(Rinv))
end

function probe_reward(r::FisherInformationReward, c::ProbeContext)
    c.waveform.label === PASSTHROUGH_LABEL && return 0.0
    pnames = c.model isa BakedModel ? c.model.params : Symbol[]
    pidx = Int[]
    for s in r.params
        i = findfirst(==(s), pnames)
        i === nothing && throw(ArgumentError(
            "parameter :$s is not a parameter of $(typeof(c.model)); it has $pnames"))
        push!(pidx, i)
    end

    # Default H: the observable's gradient wrt the state, by differencing.
    # Only defensible because every glucose observable here is linear in the
    # state, which makes the difference exact rather than approximate.
    n = length(c.x)
    H = if r.H === nothing
        obs = first(observable_names(c.model))
        h = zeros(1, n); base = observable_value(c.model, obs, c.x)
        for j in 1:n
            xp = copy(c.x); step = max(1e-6, 1e-6 * abs(c.x[j])); xp[j] += step
            h[1, j] = (observable_value(c.model, obs, xp) - base) / step
        end
        h
    else
        r.H
    end
    Rinv = r.Rinv === nothing ? Matrix{Float64}(LinearAlgebra.I, size(H, 1), size(H, 1)) : r.Rinv

    K = length(c.waveform.shape)
    u_probe = [clamp(c.u_nom + probe_amplitude(c.library, c.waveform, c.scale, k),
                     0.0, Inf) for k in 1:K]
    u_nom = fill(c.u_nom, K)

    # ── KNOWN LIMITATION: THE DESIGN IS COMPUTED AT AN ESTIMATE ──────
    #
    # Both Fisher matrices below are evaluated at `c.model`'s NOMINAL
    # parameters and at `c.x`, which is the ESTIMATOR'S CURRENT BELIEF, not
    # the true state. So the probe designed to improve the estimate is
    # computed from that same estimate. This is circular, and nothing here
    # accounts for it.
    #
    # It is a recognised problem in model-based experiment design, not an
    # oversight peculiar to this code: `galvaninBackoff2010` states that
    # "uncertainty in the model parameters can lead the constrained design
    # procedure to predict experiments that turn out to be, in practice,
    # suboptimal", and proposes a BACK-OFF strategy — shrink the design
    # toward conservatism in proportion to how uncertain the parameters
    # are, so a design is not trusted further than the estimate it rests on.
    #
    # WHEN THIS BITES. The failure is worst exactly when probing matters
    # most. If the estimate is poor, the sensitivities S = dx/dtheta are
    # evaluated at the wrong operating point, so the ranking of candidate
    # waveforms can be wrong, and the probe chosen to fix a bad estimate is
    # selected using that bad estimate. When the estimate is already good
    # the design is nearly right and the probe is nearly unnecessary.
    #
    # WHAT WOULD FIX IT, in increasing order of cost:
    #   1. Report it. `P` from the estimator is available in the trace, so a
    #      run can at least state how uncertain the design point was.
    #   2. Robust design: maximise the WORST-CASE criterion over a
    #      confidence region for theta, instead of its value at theta-hat.
    #      The min-max machinery in this file is the natural host.
    #   3. Back-off proper (`galvaninBackoff2010`).
    #   4. Bayesian design: average the criterion over the posterior
    #      (`chalonerBayesian1995`), which needs a posterior this package
    #      does not currently carry — `BayesianPosterior` in src/sysid/ is
    #      a stub.
    #
    # Option 2 is the natural next step here because the selection loop is
    # already a min-max over a discrete library; widening the inner
    # minimisation from "this theta" to "theta in a set" is a change of
    # argument, not of architecture. NOT DONE — it changes what the probe
    # optimises, which is a control-design decision.
    #
    # Derivation and the wider literature: tex/main.tex [TEX:oed-uncertainty]
    F1 = fisher_information(c.model, c.x, u_probe, c.d, c.t, c.dt, pidx, H, Rinv)
    F0 = fisher_information(c.model, c.x, u_nom,   c.d, c.t, c.dt, pidx, H, Rinv)
    crit = r.criterion === :d ? d_optimality : a_optimality
    # GAIN relative to not probing. The absolute criterion would rank a probe
    # by information the nominal input already supplies.
    return crit(F1) - crit(F0)
end

"""
    select_probe(model, lib, iv, age, x, u_nom, d, t, dt; observable, lambda, u_max)
        -> (waveform, scale, objective, reward, cost)

Greedy selection over the library. Returns the winning option AND its score
breakdown, so a run can report WHY a probe was chosen rather than only that
it was — which is most of what makes a dual-control trace interpretable.

Ties go to the earlier option, and the passthrough element is first, so a
tie between probing and not probing resolves to not probing.
"""
select_probe(model::AbstractModel, lib::WaveformLibrary, iv::InformationValue,
              age::Vector{Float64}, args...; kwargs...) =
    select_probe(model, lib, ValueOfInformationReward(iv), age, args...; kwargs...)

function select_probe(model::AbstractModel, lib::WaveformLibrary,
                       reward::AbstractProbeReward, age::Vector{Float64},
                       x::Vector{Float64}, u_nom::Float64,
                       d::AbstractVector{<:Real}, t::Real, dt::Real;
                       observable::Union{Symbol,Nothing} = nothing, lambda::Real = 1.0,
                       u_max::Real = 100.0, u_cap::Real = Inf)
    # `observable` defaults to `nothing` and is resolved from the MODEL,
    # not to a literal `:G_t`. See glucose_observable in
    # simulation/backbone.jl for why the Hovorka-only default was wrong.
    observable === nothing && (observable = glucose_observable(model))
    names = state_names(model)
    best = nothing
    cap = min(Float64(u_max), Float64(u_cap))
    for (w, s) in library_options(lib)
        # AFFORDABILITY. A scale whose first sample cannot be delivered under
        # the budget is not offered at all, rather than being selected and
        # then silently clamped — which would score an option on a probe that
        # never happens. This is what makes the budget determine the scale.
        u_nom + probe_amplitude(lib, w, s, 1) <= cap + 1e-12 || continue
        ctx = ProbeContext(model, w, s, lib, collect(float.(x)), Float64(u_nom),
                            collect(float.(d)), Float64(t), Float64(dt), age, names)
        r = probe_reward(reward, ctx)
        c = output_deviation_cost(model, lib, w, s, x, u_nom, d, t, dt,
                                   observable, Float64(u_max))
        obj = r - Float64(lambda) * c
        if best === nothing || obj > best[3]
            best = (w, s, obj, r, c)
        end
    end
    # The passthrough element is always affordable (zero amplitude), so this
    # cannot return nothing — but assert rather than assume, since a future
    # library without it would fail here silently.
    best === nothing && throw(ArgumentError(
        "no affordable option, not even passthrough — the library is missing its " *
        "boundary element."))
    return best
end

