# src/analysis/identifiability.jl
#
# Can the output pin down the PARAMETERS.
#
# ── TWO DIFFERENT QUESTIONS, ONLY ONE OF WHICH THIS PACKAGE HAD ──────
#
# STRUCTURAL identifiability is a property of the model and the
# measurement map alone: given perfect, noise-free, continuously sampled
# output, is there exactly one parameter vector that produces it? It is
# decided before any data exists.
#
# PRACTICAL identifiability is a property of an EXPERIMENT: given this
# input, this horizon, this sensor and this noise, how well are the
# parameters determined? That is what `sysid/system_identification.jl`
# answers, via the FIM spectrum.
#
# The package had only the second. The order matters and the omission was
# the wrong way round: a structurally unidentifiable parameter has an
# exactly singular FIM in exact arithmetic, so it arrives in the practical
# analysis as a small eigenvalue among other small eigenvalues, and looks
# like a poorly-designed experiment. No amount of optimal experiment
# design — which is what `dual_control/` does — can fix it, because there
# is no experiment that can. Asking the structural question first tells
# you whether the probe is worth designing at all.
#
# ── STRUCTURAL IDENTIFIABILITY IS OBSERVABILITY ──────────────────────
#
# Augment the state with the parameters and give them trivial dynamics:
#
#     z = [x; theta],   z-dot = [f(x, theta, u); 0],   y = h(x, theta)
#
# The parameters are locally structurally identifiable exactly when this
# augmented system is locally weakly observable — so the observability
# rank condition \cite{hermannKrenerNonlinear1977} answers both. This is
# the STRIKE-GOLDD construction \cite{villaverdeStructural2016}, and the
# implementation below is literally a call into `observability.jl`'s Lie
# machinery on an augmented pair. Writing a separate rank computation for
# identifiability would have been writing the same algorithm twice.
#
# ── WHAT "LOCAL" COSTS, STATED PLAINLY ───────────────────────────────
#
# The rank condition decides LOCAL identifiability: the parameter is
# isolated within some neighbourhood. It cannot distinguish a parameter
# that is globally unique from one with two isolated solutions — the
# classic case being a parameter appearing only as `theta^2`, which is
# locally identifiable everywhere except the origin and globally
# identifiable nowhere. Deciding GLOBAL identifiability needs differential
# algebra \cite{ljungGladGlobal1994, belluDAISY2007} or the Taylor-series
# coefficients \cite{pohjanpaloSystem1978}, neither of which is
# implemented here; both are declared below rather than left as a silent
# gap, following `src/models/missing_models.jl`.

"""
    _with_parameters(m::BakedModel, overrides) -> BakedModel

A copy of `m` with `patient_params` merged over by `overrides`.

Field-generic over `fieldnames(BakedModel)` rather than the positional
18-argument rebuild at `simulation/backbone.jl:359`: that form has to be
edited in lockstep with the struct, and a field dropped from it would
silently revert to whatever the constructor defaults to.

Needed because structural identifiability has to EVALUATE the model at
perturbed parameter values, not merely differentiate it at the nominal
ones — and `param_vector` reads the parameters off the model, so a
different parameter value means a different model object.
"""
function _with_parameters(m::BakedModel, overrides::NamedTuple)
    return BakedModel((f === :patient_params ?
                       merge(getfield(m, :patient_params), overrides) :
                       getfield(m, f) for f in fieldnames(BakedModel))...)
end

"""
    identifiable_parameter_names(model) -> Vector{Symbol}

The model parameters that are candidates for identification: everything in
`parameter_names` MINUS the control and disturbance inputs.

`BakedModel.params` is the argument list of the generated `f!`, and
`param_vector` fills the input slots from `u` and `d` by name — so the
inputs live in that list too. Asking whether `U_i` is identifiable is a
category error: it is a known signal, not an unknown constant, and
including it would augment the system with a state whose "parameter" is
being driven.
"""
function identifiable_parameter_names(model::AbstractModel)
    inputs = Set(vcat(control_input_names(model), disturbance_input_names(model)))
    return [p for p in parameter_names(model) if !(p in inputs)]
end

"""
    structural_identifiability(model, x0; params, u, d, t, observables, order, rtol, step)
        -> RankAnalysis

Local structural identifiability by the parameter-augmented observability
rank condition \\cite{villaverdeStructural2016, hermannKrenerNonlinear1977}.

Augments the state with `params` (defaulting to
`identifiable_parameter_names`), gives them zero dynamics, and ranks the
observability codistribution of the augmented system at `[x0; theta0]`.
Full rank `n_x + n_theta` means every parameter is locally structurally
identifiable AND every state observable, from this observable set.

`labels` on the report are the states followed by the parameters, and
`deficient` therefore names both unobservable states and unidentifiable
parameters — they are the same finding about the same rank deficiency, and
separating them would suggest they can be fixed independently.

THE VERDICT VOCABULARY IS THE SAME AS `lie_observability` AND SO ARE ITS
LIMITS. The augmented system has `n_x + n_theta` coordinates, so a
certificate needs that many Lie derivatives; nested central differencing
cannot supply them past `MAX_RELIABLE_LIE_ORDER`. On Hovorka with even a
handful of parameters this therefore returns `:inconclusive` unless the
rank saturates early — and `detail.rank_by_order` saturating well below
full rank is the practically useful signal, being evidence of a genuine
deficiency without being a proof of one.

COST: the augmented right-hand side rebuilds the model at every perturbed
parameter vector, and nested differencing evaluates it
`O((n_x+n_theta)^order)` times. Screen a few parameters at a time rather
than the whole set.
"""
function structural_identifiability(model::AbstractModel, x0::AbstractVector{<:Real};
                                    params::Union{Nothing,Vector{Symbol}} = nothing,
                                    u::AbstractVector{<:Real} = zeros(length(control_input_names(model))),
                                    d::AbstractVector{<:Real} = zeros(length(disturbance_input_names(model))),
                                    t::Real = 0.0,
                                    observables::Union{Nothing,Vector{Symbol}} = nothing,
                                    order::Union{Nothing,Int} = nothing,
                                    rtol::Real = 1e-8, step::Float64 = 1e-5)
    model isa BakedModel || throw(ArgumentError(
        "structural_identifiability needs to evaluate the model at PERTURBED " *
        "parameter values, which currently requires the baked path " *
        "(`_with_parameters` on a BakedModel). Got $(nameof(typeof(model))); " *
        "bake it first, or use `identifiability(::SysIDProblem)` for the " *
        "practical (FIM) question, which needs only ∂f/∂θ."))

    θnames = params === nothing ? identifiable_parameter_names(model) : params
    isempty(θnames) && throw(ArgumentError(
        "no parameters to analyse: $(nameof(typeof(model))) exposes " *
        "$(parameter_names(model)), all of which are inputs"))
    known = Set(parameter_names(model))
    for p in θnames
        p in known || throw(ArgumentError(
            "model has no parameter :$p; it has $(sort(collect(known)))"))
    end

    nx = length(state_names(model))
    nθ = length(θnames)
    obs = observables === nothing ? [_glucose_observable(model)] : observables

    # Nominal parameter values, from the same resolution order param_vector uses.
    pv = param_vector(model, collect(float.(u)), collect(float.(d)))
    pidx = [findfirst(==(p), parameter_names(model)) for p in θnames]
    θ0 = Float64[pv[i] for i in pidx]

    _model_at(θ) = _with_parameters(model, NamedTuple{Tuple(θnames)}(Tuple(θ)))

    f_aug = function (z)
        xz = @view z[1:nx]; θz = collect(Float64, @view z[(nx+1):(nx+nθ)])
        return vcat(continuous_rhs(_model_at(θz), xz, u, d, t), zeros(nθ))
    end
    h_aug = function (z)
        xz = collect(Float64, @view z[1:nx]); θz = collect(Float64, @view z[(nx+1):(nx+nθ)])
        m = _model_at(θz)
        return Float64[observable_value(m, s, xz) for s in obs]
    end

    n_aug = nx + nθ
    required = n_aug - 1
    ord = order === nothing ? min(required, MAX_RELIABLE_LIE_ORDER) : order
    z0 = vcat(collect(float.(x0)), θ0)

    rows = lie_derivatives(f_aug, h_aug, z0, ord; step = step)
    M = permutedims(reduce(hcat, rows))

    # Scaled coordinates: state_scales for x, nominal magnitude for theta.
    xs = scale_vector(model)
    θs = Float64[max(abs(v), 1.0) for v in θ0]
    M = M * Diagonal(vcat(xs, θs))

    labels = vcat(state_names(model), θnames)
    per_order = length(obs)
    rank_by_order = Int[first(numerical_rank(M[1:min(size(M,1), (k+1)*per_order), :];
                                            rtol = rtol)) for k in 0:ord]

    r, sv, tol, nullb = numerical_rank(M; rtol = rtol)
    verdict = r >= n_aug ? :full : (ord >= required ? :deficient : :inconclusive)
    implicated = _implicated(labels, nullb)
    saturated = length(rank_by_order) >= 2 && rank_by_order[end] == rank_by_order[end-1]

    return RankAnalysis(:structural_identifiability, :augmented_observability,
                        n_aug, r, sv, tol, verdict, labels, implicated, nullb,
                        (path = :numeric, order = ord, required_order = required,
                         order_capped = ord < required,
                         rank_by_order = rank_by_order, rank_saturated = saturated,
                         n_states = nx, n_parameters = nθ,
                         parameters = θnames, nominal = θ0, observables = obs,
                         unidentifiable = [p for p in implicated if p in θnames],
                         unobservable = [p for p in implicated if p in state_names(model)],
                         note = "local structural identifiability; global needs " *
                                "\\cite{ljungGladGlobal1994} or \\cite{pohjanpaloSystem1978}, " *
                                "neither implemented — see GlobalStructuralIdentifiability"))
end

# ── declared, cited, deliberately unimplemented ──────────────────────
#
# Same contract as `src/models/missing_models.jl` and
# `src/control/missing_architectures.jl`: a named type that refuses,
# carrying its citation, so the gap is greppable and attributable rather
# than being an absence nobody can see.

# The AbstractUnimplementedAnalysis stubs MOVED to analysis_common.jl
# (core). They are empty marker structs -- declarations that a named
# analysis is deliberately not implemented -- and that statement is true
# whether or not ModelingToolkit is loaded. Requiring the symbolic
# extension merely to NAME an unimplemented analysis would be absurd, and
# a type defined in an extension is not reachable as
# `InsulinGlucoseControl.TaylorSeriesIdentifiability` anyway.
