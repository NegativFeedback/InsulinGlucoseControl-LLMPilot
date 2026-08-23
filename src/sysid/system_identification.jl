# src/sysid/system_identification.jl
#
# System identification: estimating MODEL PARAMETERS from data.
#
# ═════════════════════════════════════════════════════════════════════════
# STUB. The interface and the identifiability analysis are real; NO FITTING
# ALGORITHM IS IMPLEMENTED. Every `identify` method refuses.
# ═════════════════════════════════════════════════════════════════════════
#
# ─────────────────────────────────────────────────────────────────────────
# WHERE THIS SITS RELATIVE TO WHAT ALREADY EXISTS
#
# Three things in this package estimate something, and conflating them is
# the easiest way to make a claim the work does not support:
#
#   estimation/       STATE estimation. Parameters are FIXED and known;
#                     the filter tracks x. UKF/EKF/PF/MHE/FIE.
#   dual_control/     PROBING to improve STATE estimation. The probe is
#                     chosen to make x better observed. Explicitly NOT
#                     parameter identification.
#   sysid/  (here)    PARAMETER estimation. The states are a nuisance; θ is
#                     the quantity of interest.
#
# They share machinery — `sensitivity_rollout` and `fisher_information` in
# dual_control/oed_fim.jl compute ∂x/∂θ and the parameter FIM, which is the
# same object an experiment designer and an identifier both need — but they
# answer different questions and their results are not interchangeable.
#
# ─────────────────────────────────────────────────────────────────────────
# WHY IDENTIFIABILITY IS IMPLEMENTED AND FITTING IS NOT
#
# Not an accident of effort. A fitting routine will ALWAYS return numbers.
# Optimizers converge on flat likelihood surfaces, report a minimum, and
# say nothing about whether the data constrained the answer. For Hovorka
# specifically this is not hypothetical: with a CGM-only sensor the model
# has 10 states and ~15 parameters observed through ONE scalar output, and
# large parameter subsets are structurally unidentifiable — different θ
# produce identical glucose. Fitting those returns a confident point
# estimate for a quantity the data cannot distinguish.
#
# `ohiot1dm_io.jl`'s header already flagged this: "the identifiability
# question decides which parameters can carry a point estimate at all".
#
# So the order is deliberate. `identifiability` works now, over the FIM
# machinery that already exists, and answers the question that gates
# everything else. `identify` refuses until a method is chosen — and the
# choice of method is a modelling decision, not a coding one.
#
# ─────────────────────────────────────────────────────────────────────────
# DATA COMES FROM `LoggedDataset`
#
# Deliberately reused rather than given a new type. A sysID problem needs
# exactly what an off-policy evaluation needs — inputs, outputs, the
# disturbances that occurred, and an honest record of where the data came
# from — and `LoggedDataset` already carries the provenance discipline
# (`:simulated` vs `:external`). Identifying parameters against a synthetic
# cohort where the TRUE θ is known is a validation exercise; identifying
# against OhioT1DM is a claim about a person. Same shape, different weight,
# and the type already records which is which.

"""
    AbstractSysIDMethod

A parameter-estimation method. Every concrete subtype below is a DECLARED
STUB whose `identify` refuses — see the file header for why the
identifiability half was built first.
"""
# Why identifiability precedes fitting, and the rank/conditioning
# contract: tex/main.tex [TEX:identifiability]
"""
    AbstractSysIDMethod

How parameters are fitted to data. Separate from `identifiability`, which
asks the prior question of whether the data can determine them at all —
fitting an unidentifiable parameter returns a number with no meaning, so
the two are deliberately not one call.

Most concrete methods here are declared stubs that refuse rather than
returning an unvalidated fit.
"""
abstract type AbstractSysIDMethod end

"""
    SysIDProblem

What is being identified, from what data, under what constraints.

    data       :: LoggedDataset                     — inputs, outputs, disturbances,
                                                      and provenance
    model      :: AbstractModel                     — structure whose parameters are fit
    parameters :: Vector{Symbol}                    — WHICH parameters; the rest are fixed
    bounds     :: Dict{Symbol,Tuple{Float64,Float64}}
    priors     :: Dict{Symbol,ParameterSpec}        — reuses the cohort generator's spec
    initial    :: Dict{Symbol,Float64}              — starting point / nominal values

`parameters` is required and explicit. Defaulting it to "all of them" is
the single most common way an identification run becomes meaningless: the
Hovorka parameter vector is not jointly identifiable from CGM, so "fit
everything" is a request the data cannot answer, and it must be a
deliberate act to ask for a large set.

`priors` reuses `ParameterSpec` from `patients/synthetic_cohort.jl` — the
same log-normal median/geometric-SD description that generates a virtual
cohort is what a Bayesian identification would use as a prior. One
description, two directions.
"""
struct SysIDProblem{M<:AbstractModel}
    data::LoggedDataset
    model::M
    parameters::Vector{Symbol}
    bounds::Dict{Symbol,Tuple{Float64,Float64}}
    priors::Dict{Symbol,ParameterSpec}
    initial::Dict{Symbol,Float64}
end

function SysIDProblem(data::LoggedDataset, model::AbstractModel,
                       parameters::AbstractVector{Symbol};
                       bounds = Dict{Symbol,Tuple{Float64,Float64}}(),
                       priors = Dict{Symbol,ParameterSpec}(),
                       initial = Dict{Symbol,Float64}())
    isempty(parameters) && throw(ArgumentError(
        "no parameters selected. `parameters` is required and explicit: " *
        "identifying 'everything' is not a well-posed request for a model " *
        "observed through one scalar output."))
    known = Set(parameter_names(model))
    unknown = [p for p in parameters if !(p in known)]
    isempty(unknown) || throw(ArgumentError(
        "model $(nameof(typeof(model))) has no parameter(s) $(unknown). " *
        "It has: $(sort(collect(known)))"))
    dup = [p for p in unique(parameters) if count(==(p), parameters) > 1]
    isempty(dup) || throw(ArgumentError("duplicate parameters: $dup"))
    return SysIDProblem{typeof(model)}(data, model, collect(Symbol, parameters),
                                        bounds, priors, initial)
end

"""
    parameter_names(model) -> Vector{Symbol}

Every parameter a model exposes for identification.

Added here because nothing provided it generically: `BakedModel` carried a
`params` field that `dual_control/minmax_selection.jl` reached into with
`c.model isa BakedModel ? c.model.params : Symbol[]`, so every other model
type silently identified nothing. Dispatch, with an empty fallback that is
honest rather than a type check that is silently wrong.
"""
parameter_names(::AbstractModel) = Symbol[]
parameter_names(m::BakedModel) = copy(m.params)

"""
    IdentifiabilityReport

    parameters   :: Vector{Symbol}
    fim          :: Matrix{Float64}       — parameter Fisher information
    eigenvalues  :: Vector{Float64}       — of the FIM, ascending
    rank         :: Int                   — numerical rank
    condition    :: Float64               — λ_max / λ_min
    identifiable :: Vector{Symbol}        — pass the per-parameter screen
    unidentifiable :: Vector{Symbol}      — do NOT
    verdict      :: Symbol                — :identifiable | :partial | :unidentifiable

`condition` is the number to look at. A FIM with a condition number of
1e12 has directions in parameter space the data does not constrain at all;
a fit will still report values along them, determined by the optimizer's
starting point rather than by the data.

RANK IS NUMERICAL, not exact. The FIM is built from a finite-difference
sensitivity rollout, so an exactly-zero eigenvalue arrives as ~1e-16 and a
tolerance is unavoidable. `rtol` is exposed rather than hidden for that
reason.
"""
struct IdentifiabilityReport
    parameters::Vector{Symbol}
    fim::Matrix{Float64}
    eigenvalues::Vector{Float64}
    rank::Int
    condition::Float64
    identifiable::Vector{Symbol}
    unidentifiable::Vector{Symbol}
    verdict::Symbol
end

"""
    identifiability(problem; u, d, t0, dt, H, Rinv, rtol) -> IdentifiabilityReport

Can these parameters be identified from this experiment at all?

THIS IS THE ONE PART OF `sysid/` THAT COMPUTES SOMETHING. It runs the
parameter sensitivity rollout already used for optimal experiment design,
forms the parameter FIM, and reports its spectrum.

Interpretation, which matters more than the numbers:

  * a near-zero eigenvalue means a DIRECTION in parameter space — often a
    combination, not a single parameter — that the output does not respond
    to over this horizon;
  * per-parameter screening uses the FIM diagonal, so it catches a
    parameter with no individual influence but NOT a pair that is
    influential only in combination. The condition number catches that;
    a clean per-parameter list with a huge condition number means the
    parameters are individually informed and jointly confounded.

The experiment (`u`, `d`, horizon) is an argument because identifiability
is a property of the EXPERIMENT, not of the model alone. The same
parameters can be identifiable under a meal challenge and hopeless at
basal steady state — which is the entire premise of optimal experiment
design.
"""
function identifiability(problem::SysIDProblem;
                          u::AbstractVector{<:Real},
                          d::AbstractVector{<:Real} = Float64[],
                          x0::Union{Vector{Float64},Nothing} = nothing,
                          t0::Real = 0.0, dt::Real = 5.0,
                          H::Union{Matrix{Float64},Nothing} = nothing,
                          Rinv::Union{Matrix{Float64},Nothing} = nothing,
                          rtol::Real = 1e-8)
    m = problem.model
    names = parameter_names(m)
    isempty(names) && throw(ArgumentError(
        "model $(nameof(typeof(m))) exposes no parameters (`parameter_names` " *
        "returns empty), so identifiability cannot be assessed. Bake the model, " *
        "or add a `parameter_names` method for this type."))
    pidx = [findfirst(==(p), names) for p in problem.parameters]
    start = x0 === nothing ? copy(problem.data.patient.initial_state) : x0

    # Default observable: the first state the sensor sees. A CGM-only
    # experiment is one row, which is exactly the hard case this is for.
    nx = length(state_names(m))
    Hm = H === nothing ? _default_H(m, start) : H
    Rm = Rinv === nothing ? Matrix(1.0LinearAlgebra.I, size(Hm, 1), size(Hm, 1)) : Rinv
    dd = isempty(d) ? zeros(length(disturbance_input_names(m))) : collect(Float64, d)

    F = fisher_information(m, start, collect(Float64, u), dd, Float64(t0),
                            Float64(dt), pidx, Hm, Rm)
    ev = sort(real.(LinearAlgebra.eigvals(LinearAlgebra.Symmetric(F))))
    λmax = maximum(abs, ev)
    tol = rtol * max(λmax, eps())
    rank = count(>(tol), ev)
    cond = λmax / max(minimum(abs, ev), eps())

    diag = LinearAlgebra.diag(F)
    dtol = rtol * max(maximum(abs, diag), eps())
    ident   = [p for (i, p) in pairs(problem.parameters) if abs(diag[i]) > dtol]
    unident = [p for (i, p) in pairs(problem.parameters) if abs(diag[i]) <= dtol]
    verdict = isempty(unident) ? (rank == length(problem.parameters) ?
                                   :identifiable : :partial) :
              (length(unident) == length(problem.parameters) ? :unidentifiable : :partial)
    return IdentifiabilityReport(copy(problem.parameters), F, ev, rank, cond,
                                  ident, unident, verdict)
end

"""
    _default_H(model, x) -> Matrix{Float64}

Measurement Jacobian ∂y/∂x for the model's glucose observable, evaluated
at `x` by central differences.

NOT A SELECTOR ROW. The first version looked the observable up in
`state_names` and wrote a 1 in that column, which fails outright on
Hovorka: `G_t` is not a state there but an ELIMINATED variable,
`Q1 / (V_G · BW)`, recovered through a generated function. `state_names`
returns the 10 post-`structural_simplify` states and `G_t` is not among
them, so the lookup returned `nothing` and the whole identifiability path
threw.

Differentiating `observable_value` instead is both correct and generic: it
picks up the `1/(V_G·BW)` scaling that a selector row silently omits — and
that scaling is ~0.006 for a 70 kg patient, so treating it as 1.0 would
inflate the FIM by four orders of magnitude and make everything look
beautifully identifiable.

Central differences rather than ForwardDiff because `observable_value`
goes through a generated closure whose dual-number tolerance is not
guaranteed; the step is scaled per state, since this model's states span
five orders of magnitude.
"""
function _default_H(m::AbstractModel, x::AbstractVector{<:Real})
    sn = state_names(m)
    obs = observable_names(m)
    sym = findfirst(s -> s in (:G_t, :G, :G_u), obs)
    sym === nothing && throw(ArgumentError(
        "cannot infer a glucose observable for $(nameof(typeof(m))) " *
        "(it has $(obs)); pass `H` explicitly."))
    name = obs[sym]
    H = zeros(1, length(sn))
    for j in eachindex(sn)
        h = max(abs(x[j]), 1.0) * cbrt(eps())
        xp = collect(Float64, x); xm = collect(Float64, x)
        xp[j] += h; xm[j] -= h
        H[1, j] = (observable_value(m, name, xp) - observable_value(m, name, xm)) / (2h)
    end
    return H
end

# ─────────────────────────────────────────────────────────────────────────
# Methods — ALL STUBS
#
# Each records what it would need, so choosing one is a decision about
# modelling rather than an exercise in reading papers from scratch.

"""
    PredictionErrorMethod(; loss = :l2)

STUB. Minimize output prediction error over θ — the workhorse of classical
sysID (Ljung). Needs: a simulation-error vs one-step-ahead choice (they
differ substantially for a stiff physiological model), a loss, and a
box-constrained optimizer — `solve_box_mpc`'s L-BFGS-B path is the obvious
reuse.
"""
struct PredictionErrorMethod <: AbstractSysIDMethod
    loss::Symbol
end
PredictionErrorMethod(; loss::Symbol = :l2) = PredictionErrorMethod(loss)

"""
    MaximumLikelihood(; noise = :gaussian)

STUB. PEM with an explicit noise model, which is what turns a fit into a
covariance estimate: the inverse FIM at the optimum is the asymptotic
parameter covariance, and `identifiability` already computes that FIM.
"""
struct MaximumLikelihood <: AbstractSysIDMethod
    noise::Symbol
end
MaximumLikelihood(; noise::Symbol = :gaussian) = MaximumLikelihood(noise)

"""
    BayesianPosterior(; sampler = :nuts)

STUB. Posterior over θ rather than a point estimate — the honest answer
when parameters are only partially identifiable, because a flat direction
shows up as a wide marginal instead of an arbitrary number. Priors come
from `SysIDProblem.priors`, which is the same `ParameterSpec` the virtual
cohort generator samples from. Would add a sampler dependency.
"""
struct BayesianPosterior <: AbstractSysIDMethod
    sampler::Symbol
end
BayesianPosterior(; sampler::Symbol = :nuts) = BayesianPosterior(sampler)

"""
    JointStateAugmentation(; filter = :ukf)

STUB. Append θ to the state with zero (or random-walk) dynamics and run an
existing filter. Cheapest path given `estimation/` already exists, and the
one that tracks TIME-VARYING parameters — insulin sensitivity has a
circadian profile, so a constant-θ fit is misspecified for real data.

Carries a known failure mode worth stating before anyone implements it:
the augmented filter's covariance for an unidentifiable parameter does not
diverge, it merely stops shrinking, so the filter reports a confident
wrong value rather than an error.
"""
struct JointStateAugmentation <: AbstractSysIDMethod
    filter::Symbol
end
JointStateAugmentation(; filter::Symbol = :ukf) = JointStateAugmentation(filter)

"""
    SubspaceIdentification(; order = nothing)

STUB. N4SID/MOESP-style identification of a LINEAR state-space model
directly from data — a different target from the others: it identifies a
black-box linear system, not Hovorka's physiological parameters. Pairs
with `models/linearization.jl`, and would give the linear MPC and Kalman
paths a data-driven model instead of a linearized mechanistic one.
"""
struct SubspaceIdentification <: AbstractSysIDMethod
    order::Union{Int,Nothing}
end
SubspaceIdentification(; order::Union{Int,Nothing} = nothing) =
    SubspaceIdentification(order)

"""
    SysIDResult

The shape a fit will return. Nothing constructs one yet.

`identifiability` is a FIELD, not an optional extra: a parameter estimate
without the identifiability verdict that produced it is exactly the
artifact this module is arranged to prevent.
"""
struct SysIDResult
    estimates::Dict{Symbol,Float64}
    covariance::Union{Matrix{Float64},Nothing}
    identifiability::IdentifiabilityReport
    method::Symbol
    converged::Bool
    objective::Float64
    provenance::Symbol
    diagnostics::Dict{Symbol,Any}
end

"""
    identify(problem::SysIDProblem, method::AbstractSysIDMethod) -> SysIDResult

NOT IMPLEMENTED — every method refuses.

Refusing rather than shipping a least-squares placeholder is the same
convention `BootstrapCohort`, `CopulaCohort`, `DallaManCohort` and
`DoublyRobust` follow. A placeholder here would be worse than elsewhere: it
would return plausible physiological parameters, and nothing downstream
could tell them from identified ones.

`identifiability(problem; ...)` works and is the part worth running first.
"""
identify(::SysIDProblem, method::AbstractSysIDMethod) = throw(ArgumentError(
    "$(nameof(typeof(method))) is a declared stub — src/sysid/ implements the " *
    "problem/result interface and identifiability analysis, but no fitting " *
    "algorithm. See the file header for why that order was chosen. " *
    "`identifiability(problem; u = ...)` runs today and decides whether " *
    "fitting these parameters is meaningful at all."))
