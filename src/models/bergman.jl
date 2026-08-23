# src/models/bergman.jl
#
# Bergman "minimal model" of glucose-insulin dynamics.
#
# ── FIDELITY: :faithful ──────────────────────────────────────────────
#
# These are the published minimal-model equations. The model is small and
# unambiguous enough to transcribe directly, unlike UVA/Padova (see
# uva_padova.jl, which is :approximate for exactly that reason).
#
#   dG/dt   = -(p1 + X_r)*G + p1*Gb + D_g/V_G
#   dX_r/dt = -p2*X_r + p3*(I_p - Ib)
#   dI_p/dt = -n*(I_p - Ib) + U_i/V_I
#
# G   plasma glucose concentration      X_r remote insulin ACTION
# I_p plasma insulin concentration      D_g exogenous glucose appearance
# U_i insulin infusion rate
#
# Parameter values are the commonly quoted normal-subject estimates. They
# are NOT fitted to any patient here, and p3 in particular varies by an
# order of magnitude across published cohorts.
#
# ── DESIGN-CAPABLE ONLY, NOT A SIMULATOR ─────────────────────────────
#
# `is_simulator_capable` is FALSE, preserving the decision recorded in this
# file's original placeholder. The minimal model's structural limits are
# documented rather than folklore, and the biases are systematic and in
# KNOWN DIRECTIONS — which is precisely what disqualifies it as ground
# truth while leaving it perfectly good as a controller's internal model.
# See the literature block below. Estimators assert
# `is_design_capable`; `simulate` will refuse this model as a plant.
#
# ── UNITS: mg/dL, NOT mmol/L ─────────────────────────────────────────
#
# Deliberate, and part of why this model earns its place here. The minimal
# model is conventionally in mg/dL and Hovorka in mmol/L, so a target of
# 6.0 means "good control" in one and "profound hypoglycemia" (6 mg/dL) in
# the other. Anything in the package silently assuming mmol/L — a
# hardcoded band, a default target — is wrong for this model, and having
# it registered is what makes that visible instead of theoretical.
#
# The glucose observable is named `:G`, NOT `:G_t`. Also deliberate: it
# exercises the configured-observable machinery
# (`NMPCController(...; observable = :G)`) rather than letting consumers
# keep working by coincidence because two models agreed on a symbol.
#
# ── LITERATURE (canonical sources for the manual refactor) ───────────
#   [@bergmanPhysiologic1981]  the original minimal-model formulation
#   [@bergmanMinimal2003]      Bergman's own biographical retrospective —
#                              the clearest statement of what the model
#                              was and was not intended to represent
#   [@bergmanOrigins2021]      later history/origins account
#
# READ BEFORE USING AS A DESIGN MODEL — the minimal model's known
# structural limits are documented, not folklore, and they bear directly
# on whether an estimator built against it can be trusted:
#   [@caumoMinimal1996]           "Is the minimal model too minimal?"
#   [@cobelliOverestimation1998]  overestimation of glucose effectiveness
#   [@cobelliMinimal1999]         S_G overestimation / S_I underestimation
#   [@quonNonInsulinMediated1994] non-insulin-mediated glucose disposal
# These four are the reason Bergman is a design model here and not a
# simulator: the biases are systematic and in known directions.

@parameters p1 = 0.028   # glucose effectiveness, min^-1
@parameters p2 = 0.025   # remote insulin action decay, min^-1
@parameters p3 = 1.3e-5  # remote insulin action gain, mL/(uU*min^2)
@parameters n_ins = 0.09 # plasma insulin clearance, min^-1
@parameters Gb = 90.0    # basal glucose, mg/dL
@parameters Ib = 10.0    # basal insulin, uU/mL
@parameters V_G = 117.0  # glucose distribution volume, dL
@parameters V_I = 12.0   # insulin distribution volume, L

@variables G(t)          # plasma glucose, mg/dL
@variables X_r(t)        # remote insulin action, min^-1
@variables I_p(t)        # plasma insulin, uU/mL

# Inputs deliberately named DIFFERENTLY from Hovorka's (`U_i_b`/`D_g_b`,
# not `U_i`/`D_g`). An actuator or disturbance profile built for one model
# must not silently bind to the other — the whole point of validating
# channel configs against `control_input_names(model)` is that a mismatch
# is an error rather than a coincidence.
@variables U_i_b(t) [input = true]   # insulin infusion rate, uU/min
@variables D_g_b(t) [input = true]   # glucose appearance rate, mg/min

bergman_eqs = [
    D(G)   ~ -(p1 + X_r) * G + p1 * Gb + D_g_b / V_G,
    D(X_r) ~ -p2 * X_r + p3 * (I_p - Ib),
    D(I_p) ~ -n_ins * (I_p - Ib) + U_i_b / V_I,
]

@named Bergman_minimal = System(bergman_eqs, t)
BergmanModel_sys = mtkcompile(Bergman_minimal; inputs = [U_i_b, D_g_b])
const BergmanTrace = trace_states(Bergman_minimal, BergmanModel_sys)

"""
    BergmanModel(patient_params::NamedTuple = NamedTuple())

The Bergman minimal model as an `AbstractModel`. Same contract as
`HovorkaModel` — `advance` / `observable_value` / `state_names` — so every
estimator and controller works against it unchanged.

Three states against Hovorka's ten, glucose in mg/dL rather than mmol/L,
and differently named inputs and observable. All of those are useful: it
is a far cheaper plant to sweep a combination matrix against, and it fails
loudly if anything in the stack assumes Hovorka's state count, names, or
units.

DESIGN-CAPABLE ONLY — see the header. `simulate` rejects it as a plant.
"""
struct BergmanModel{P<:NamedTuple} <: AbstractModel
    sys::System
    trace::ModelStateTrace
    patient_params::P
end

BergmanModel(patient_params::NamedTuple = NamedTuple()) =
    BergmanModel(BergmanModel_sys, BergmanTrace, patient_params)

is_simulator_capable(::BergmanModel) = false
is_design_capable(::BergmanModel) = true

state_names(m::BergmanModel) = m.trace.post_simplify_states
control_input_names(::BergmanModel) = [:U_i_b]
disturbance_input_names(::BergmanModel) = [:D_g_b]
nonnegative_states(::BergmanModel) = registry_model(:bergman).nonnegative_states
glucose_units(::BergmanModel) = registry_model(:bergman).glucose_units
insulin_units(::BergmanModel) = registry_model(:bergman).insulin_units
meal_units(::BergmanModel) = registry_model(:bergman).meal_units
state_scales(::BergmanModel) = registry_model(:bergman).state_scales

const BERGMAN_STATE_SYMS = Dict{Symbol,Any}(:G => G, :X_r => X_r, :I_p => I_p)
const BERGMAN_INPUT_SYMS = Dict{Symbol,Any}(:U_i_b => U_i_b, :D_g_b => D_g_b)
const BERGMAN_PARAM_SYMS = Dict{Symbol,Any}(
    :p1 => p1, :p2 => p2, :p3 => p3, :n_ins => n_ins,
    :Gb => Gb, :Ib => Ib, :V_G => V_G, :V_I => V_I)
const BERGMAN_PARAM_DEFAULTS = Dict{Symbol,Float64}(
    :p1 => 0.028, :p2 => 0.025, :p3 => 1.3e-5, :n_ins => 0.09,
    :Gb => 90.0, :Ib => 10.0, :V_G => 117.0, :V_I => 12.0)

function _bergman_param_map(patient_params::NamedTuple)
    merged = merge(BERGMAN_PARAM_DEFAULTS, Dict{Symbol,Any}(pairs(patient_params)))
    return Dict{Any,Float64}(BERGMAN_PARAM_SYMS[k] => Float64(v)
                             for (k, v) in merged if haskey(BERGMAN_PARAM_SYMS, k))
end

_bergman_u0_map(m::BergmanModel, x::AbstractVector{<:Real}) =
    Dict{Any,Float64}(BERGMAN_STATE_SYMS[s] => Float64(x[i])
                      for (i, s) in pairs(state_names(m)))

function advance(model::BergmanModel, x::AbstractVector{<:Real},
                  u::AbstractVector{<:Real}, d::AbstractVector{<:Real},
                  t::Real, dt::Real)
    p = _bergman_param_map(model.patient_params)
    cn, dn = control_input_names(model), disturbance_input_names(model)
    length(u) == length(cn) || throw(DimensionMismatch(
        "expected $(length(cn)) control input(s) $cn, got $(length(u))"))
    length(d) == length(dn) || throw(DimensionMismatch(
        "expected $(length(dn)) disturbance input(s) $dn, got $(length(d))"))
    for (i, s) in pairs(cn); p[BERGMAN_INPUT_SYMS[s]] = Float64(u[i]); end
    for (i, s) in pairs(dn); p[BERGMAN_INPUT_SYMS[s]] = Float64(d[i]); end
    prob = ODEProblem(model.sys, merge(_bergman_u0_map(model, x), p),
                       (float(t), float(t) + float(dt)))
    sol = solve(prob, Tsit5(); save_everystep = false, save_start = false)
    return Vector{Float64}(sol.u[end])
end

observable_names(m::BergmanModel) = state_names(m)

"""
    observable_value(m::BergmanModel, sym, x)

`G` IS a state here, not an eliminated algebraic variable — the minimal
model has no `G_t`-style observable to recover, so `observable_names` is
just `state_names` and this is a lookup by name.
"""
function observable_value(m::BergmanModel, sym::Symbol, x::AbstractVector{<:Real})
    i = findfirst(==(sym), state_names(m))
    i === nothing && throw(ArgumentError(
        "model $(typeof(m)) has no observable :$sym; it has $(observable_names(m))"))
    return Float64(x[i])
end
