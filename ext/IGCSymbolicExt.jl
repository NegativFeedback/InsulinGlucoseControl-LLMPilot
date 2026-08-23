# ext/IGCSymbolicExt.jl — the LIVE-SYMBOLIC path, as a soft dependency.
#
# Loads on `using ModelingToolkit`. Holds the three MTK model definitions
# and registers their constructors with the core, so `symbolic_model(:hovorka)`
# works in a session that has MTK and errors informatively in one that
# does not.
#
# WHY IT IS OUT OF THE CORE. MTK does runtime code generation, which
# `--trim` prohibits, and it segfaults inside its own `precompile.jl`
# during a PackageCompiler run (measured 2026-08-21: signal 11, 696M
# allocations). It also drags ~600 MiB of artifacts. None of that can be
# in a shared library, and the baked path exists precisely so it need not
# be — `BakedModel` + `RK4Integrator` is the compiled runtime.
#
# NOTHING HERE IS A REIMPLEMENTATION. The model files are the same ones the
# core used to include; only the module they land in changed.
module IGCSymbolicExt

using ModelingToolkit
# The model files advance via solve(prob, Tsit5()). OrdinaryDiffEq is the
# extension's SECOND trigger for that reason -- see Project.toml.
using OrdinaryDiffEq
using InsulinGlucoseControl
using LinearAlgebra, Random
# Unitful, because hovorka.jl declares a DIMENSION (`@dimension IU`) and
# annotates with `u"..."`. Both are macros, and a macro must be in scope in
# the module that expands it -- Unitful being a hard dep of the core is not
# enough. The failure is `UndefVarError: @dimension not defined`, which
# reads like a missing package rather than a missing import.
using Unitful
# `remake` is SciMLBase's, and the model files call it to rebuild a cached
# template ODEProblem per patient. SciMLBase is a hard dep of the core, but
# the name still has to be in scope HERE.
using SciMLBase: remake

# EXTENDING, NOT SHADOWING. Inside an extension module a bare
# `state_names(m::HovorkaModel) = ...` defines a NEW function local to this
# module rather than adding a method to the core's. Every generic the model
# files extend must be imported by name, or the models load cleanly and are
# invisible to every caller — the failure is silent, which is why this list
# is explicit rather than a `using`.
import InsulinGlucoseControl: _rank_analysis, _implicated, RankAnalysis,
    analysis_reference, numerical_rank, scale_vector, accessibility, analyze, controllability_gramian, controllability_matrix, empirical_observability_gramian, finite_horizon_gramian, identifiable_parameter_names, input_jacobian, is_hurwitz, lie_bracket, lie_derivatives, lie_observability, measurement_jacobian, observability, observability_gramian, observability_matrix, pbh_analysis, reachability, staircase_subspace, structural_identifiability,
    symbolic_lie_observability, advance, assert_dimensionality,
    build_patient_problem, control_input_names, disturbance_input_names,
    glucose_units, insulin_units, is_design_capable, is_simulator_capable,
    meal_units, nonnegative_states, observable_names, observable_value,
    propagate_ensemble, state_names, state_scales, trace_states, var_symbol,
    AbstractModel, Patient

const _SRC = joinpath(dirname(dirname(pathof(InsulinGlucoseControl))), "src", "models")

include(joinpath(_SRC, "state_trace.jl"))
include(joinpath(_SRC, "hovorka.jl"))
include(joinpath(_SRC, "bergman.jl"))
include(joinpath(_SRC, "uva_padova.jl"))

# ANALYSIS. Excluded from the compiled core by decision, not by necessity:
# the linear rank tests would compile, but a linear-only answer about a
# nonlinear model reads as authoritative and is not. See the note in
# src/analysis/analysis_common.jl.
const _ANALYSIS = joinpath(dirname(_SRC), "analysis")
include(joinpath(_ANALYSIS, "reachability.jl"))
include(joinpath(_ANALYSIS, "observability.jl"))
include(joinpath(_ANALYSIS, "identifiability.jl"))

# Nonlinear observability by exact symbolic differentiation. Moved here
# from src/analysis/observability.jl: it calls ModelingToolkit.observed /
# .unknowns and Symbolics.substitute. The linear rank tests stayed in the
# core, which needs only A and C.
function symbolic_lie_observability(model::AbstractModel, x::AbstractVector{<:Real};
                                    u::AbstractVector{<:Real} = zeros(length(control_input_names(model))),
                                    d::AbstractVector{<:Real} = zeros(length(disturbance_input_names(model))),
                                    t::Real = 0.0,
                                    observables::Union{Nothing,Vector{Symbol}} = nothing,
                                    order::Union{Nothing,Int} = nothing,
                                    rtol::Real = 1e-8, scale::Bool = true,
                                    max_chars::Int = MAX_SYMBOLIC_EXPR_CHARS,
                                    param_overrides::AbstractDict = Dict{Symbol,Float64}())
    xs, f, sys = _symbolic_dynamics(model)
    nx = length(xs)
    obs = observables === nothing ? [_glucose_observable(model)] : observables
    required = nx - 1
    ord = order === nothing ? required : order

    osubs = _observed_substitutions(sys)
    hs = [_inline_observed(_symbolic_observable(model, s, xs), osubs) for s in obs]
    subs = _numeric_substitution(model, sys, xs, x, u, d, t; overrides = param_overrides)

    rows = Vector{Vector{Float64}}()
    rank_by_order = Int[]
    reached = -1
    aborted_at = nothing
    current = hs
    for k in 0:ord
        for Lk in current
            g = Symbolics.gradient(Lk, collect(xs))
            push!(rows, Float64[_eval_symbolic(gi, subs, "d(L_f^$k h)/dx") for gi in g])
        end
        reached = k
        push!(rank_by_order,
              first(numerical_rank(permutedims(reduce(hcat, rows)); rtol = rtol)))
        # Full rank cannot be undone by more rows; stop early.
        rank_by_order[end] >= nx && break
        k == ord && break
        nxt = Any[]
        for Lk in current
            g = Symbolics.gradient(Lk, collect(xs))
            e = Symbolics.simplify(sum(g[i] * f[i] for i in 1:nx))
            if length(string(e)) > max_chars
                aborted_at = (k + 1, length(string(e)))
                break
            end
            push!(nxt, e)
        end
        aborted_at === nothing || break
        current = nxt
    end

    M = permutedims(reduce(hcat, rows))
    scale && (M = M * Diagonal(scale_vector(model)))
    r, sv, tol, nullb = numerical_rank(M; rtol = rtol)
    verdict = r >= nx ? :full : (reached >= required ? :deficient : :inconclusive)

    return RankAnalysis(:observability, :lie_observability_rank, nx, r, sv, tol, verdict,
                        state_names(model), _implicated(state_names(model), nullb), nullb,
                        (path = :symbolic, order = reached, required_order = required,
                         order_capped = reached < required,
                         rank_by_order = rank_by_order,
                         observables = obs,
                         aborted_at_order = aborted_at === nothing ? nothing : aborted_at[1],
                         aborted_expr_chars = aborted_at === nothing ? 0 : aborted_at[2],
                         note = verdict === :full ?
                            "exact derivatives: this is a certificate of local weak observability" :
                            verdict === :deficient ?
                            "exact derivatives to the required order: the deficiency is real" :
                            "expression swell stopped the recursion before the required order; nothing is claimed"))
end

function __init__()
    InsulinGlucoseControl.register_symbolic!(:hovorka,    HovorkaModel,    HovorkaModel_sys)
    InsulinGlucoseControl.register_symbolic!(:bergman,    BergmanModel,    BergmanModel_sys)
    InsulinGlucoseControl.register_symbolic!(:uva_padova, UVAPadovaModel,  UVAPadovaModel_sys)
    return nothing
end

end # module
