# src/models/uva_padova.jl
#
# ══ FIDELITY: :approximate — READ THIS BEFORE CITING ANYTHING ════════
#
# This is NOT the UVA/Padova simulator and must never be reported as one.
# It is a structural approximation of the S2008 core (Dalla Man meal
# model): the same compartment TOPOLOGY — two-compartment glucose, two
# compartment insulin, three-compartment oral absorption, two-compartment
# subcutaneous insulin, delayed insulin action, saturable utilization —
# with parameters that are plausible round numbers rather than published
# or fitted values.
#
# It was written to EXERCISE WIRING: a second multi-state plant with
# different state names, a different state count, and mg/dL units, so the
# combination matrix has something to sweep that is not Hovorka. Any
# metric it produces describes this file, not UVA/Padova.
#
# What would make it :faithful — none of which is done here:
#   * transcribing the published equations from [@dallamanMeal2007]
#     (S2008) or [@manUVA2014] (S2013) with the paper in hand,
#   * the published parameter values, and
#   * a cohort generated per the strategy below rather than one nominal
#     parameter set.
# Until then the fidelity field in MODEL_REGISTRY says :approximate and
# that is load-bearing, not decorative.
#
# ── DECISION TAKEN: follow Dalla Man et al. 2014 ─────────────────────
#
# Generate the virtual cohort per the statistical strategy in
# [@manUVA2014] rather than reusing a distributed parameter table.
#
# WHY THIS MATTERS BEYOND CONVENIENCE. The S2008/S2013 EQUATIONS are
# published and freely reimplementable ([@dallamanMeal2007] for the meal
# model, [@manUVA2014] for the S2013 changes). The VIRTUAL PATIENT
# COHORT is a different artifact: it ships with the licensed T1DMS
# distribution (The Epsilon Group). Third-party copies exist — notably
# `vpatient_params.csv` circulated via the Python package simglucose,
# which is in turn the basis of at least one Julia repo claiming to be a
# UVA/Padova implementation. That chain does not clearly grant rights
# anyone downstream can pass on, and simglucose's own "research purpose
# only" wording sits awkwardly with the MIT license it declares.
# Generating our own cohort from the published strategy sidesteps the
# question entirely and makes cohort-level results publishable without a
# licensing footnote. This is the reason to do it, not fastidiousness.
#
# ── VERSION CHOICE ───────────────────────────────────────────────────
#
# Pick the target version BEFORE writing equations; they are not
# supersets of one another in the ways that matter here.
#
#   S2008  [@dallamanMeal2007], [@kovatchevSilico2009]
#          The base meal model and the in-silico-trial proof of concept.
#          No glucagon, older hypoglycemia kinetics, no diurnal
#          variation. This is what simglucose implements, so it is the
#          right target if the near-term goal is a cross-check against
#          an independent implementation.
#
#   S2013  [@manUVA2014]
#          Adds glucagon kinetics/secretion/action, and insulin-dependent
#          utilization that rises nonlinearly below a glucose threshold.
#          Also the source of the cohort-generation strategy above.
#
#   S2017  [@visentinUVA2018d]
#          Time-varying patient models: diurnal insulin sensitivity
#          (morning/afternoon/evening) and the dawn phenomenon. Given how
#          much weight plant time-variance carries in this project's
#          uncertainty framing, this is the structurally relevant target
#          — a time-invariant simulator cannot exercise the estimator's
#          ability to track a drifting plant, which is much of the point.
#          See also [@visentinOneDay2016] for one-day Bayesian cloning of
#          real subjects, and [@cobelliDeveloping2023] for the current
#          state of the simulator lineage.
#
# THE APPROXIMATION BELOW TARGETS S2008, per the suggested path: implement
# the S2008 core first and verify it against simglucose (that comparison
# is then a unit test of the base equations, not a claim about the whole
# simulator), then extend toward S2013/S2017. That verification has NOT
# been done — it is what would move this from :approximate toward
# :faithful. If validating against simglucose, force at PHYSIOLOGICAL
# basal — steady-state basal is u2ss*BW/6000 U/min, ~0.02 U/min for a
# 100 kg adult. Agreement measured under non-physiological forcing is
# close to meaningless, which is the flaw in the Julia repo mentioned
# above.
#
# ── RELATED ──────────────────────────────────────────────────────────
#   [@dallamanSystem2006a]   oral glucose absorption submodel
#   [@dallamanPhysical2009]  physical activity added to the meal model
#   [@wilinskaSimulation2008] comparison of simulation models for
#                             in-silico closed-loop testing

@parameters BW_u = 70.0     # body weight, kg
@parameters V_Gu = 1.88     # glucose distribution volume, dL/kg
@parameters V_Iu = 0.05     # insulin distribution volume, L/kg
@parameters k_1 = 0.065     # Gp -> Gt rate, min^-1
@parameters k_2 = 0.079     # Gt -> Gp rate, min^-1
@parameters m_1 = 0.190     # liver/plasma insulin exchange, min^-1
@parameters m_2 = 0.484
@parameters m_4 = 0.194     # peripheral insulin clearance, min^-1
@parameters k_max = 0.0558  # max gastric emptying, min^-1
@parameters k_abs = 0.057   # gut absorption, min^-1
@parameters f_bio = 0.90    # bioavailability
@parameters kp_1 = 2.70     # EGP intercept, mg/kg/min
@parameters kp_2 = 0.0021   # EGP glucose sensitivity, min^-1
@parameters kp_3 = 0.009    # EGP insulin sensitivity, mg/kg/min per pmol/L
@parameters k_i = 0.0079    # insulin delay for EGP, min^-1
@parameters k_p = 0.0331    # insulin delay for utilization, min^-1
@parameters V_m0 = 2.50     # basal utilization, mg/kg/min
@parameters V_mx = 0.047    # insulin-dependent utilization gain
@parameters K_m0 = 225.59   # Michaelis constant, mg/kg
@parameters k_d = 0.0164    # subcutaneous insulin transit, min^-1
@parameters k_a1 = 0.0018   # subcutaneous absorption 1, min^-1
@parameters k_a2 = 0.0182   # subcutaneous absorption 2, min^-1
@parameters F_cns = 1.0     # CNS glucose uptake, mg/kg/min

@variables Gp(t)     # plasma glucose mass, mg/kg
@variables Gt(t)     # tissue glucose mass, mg/kg
@variables Il(t)     # liver insulin, pmol/kg
@variables Ip_u(t)   # plasma insulin, pmol/kg
@variables I_1(t)    # insulin delay 1, pmol/L
@variables I_d(t)    # delayed insulin (EGP), pmol/L
@variables X_u(t)    # insulin action on utilization, pmol/L
@variables Isc1(t)   # subcutaneous insulin 1, pmol/kg
@variables Isc2(t)   # subcutaneous insulin 2, pmol/kg
@variables Qsto1(t)  # stomach, solid, mg
@variables Qsto2(t)  # stomach, liquid, mg
@variables Qgut(t)   # gut, mg

@variables G_u(t)    # plasma glucose CONCENTRATION, mg/dL — the observable
@variables I_u(t)    # plasma insulin concentration, pmol/L

@variables U_i_u(t) [input = true]   # insulin infusion, pmol/kg/min
@variables D_g_u(t) [input = true]   # ingested glucose rate, mg/min

uva_eqs = [
    # Observables, eliminated by mtkcompile — the same mechanism Hovorka's
    # G_t uses, so `observable_value` recovers them generically.
    G_u ~ Gp / V_Gu,
    I_u ~ Ip_u / V_Iu,

    # Glucose subsystem. EGP is floored at zero via ifelse rather than left
    # unbounded: unlike Hovorka (where the published model is unbounded and
    # we reproduce that faithfully), nothing here is being reproduced, so
    # there is no fidelity argument for keeping a non-physical branch.
    D(Gp) ~ ifelse(kp_1 - kp_2 * Gp - kp_3 * I_d > 0.0,
                    kp_1 - kp_2 * Gp - kp_3 * I_d, 0.0) +
             f_bio * k_abs * Qgut / BW_u -
             F_cns - k_1 * Gp + k_2 * Gt,
    D(Gt) ~ -(V_m0 + V_mx * X_u) * Gt / (K_m0 + Gt) + k_1 * Gp - k_2 * Gt,

    # Insulin subsystem
    D(Il)   ~ -(m_1 + 0.0) * Il + m_2 * Ip_u,
    D(Ip_u) ~ -(m_2 + m_4) * Ip_u + m_1 * Il + k_a1 * Isc1 + k_a2 * Isc2,

    # Insulin action delays
    D(I_1) ~ -k_i * (I_1 - I_u),
    D(I_d) ~ -k_i * (I_d - I_1),
    D(X_u) ~ -k_p * X_u + k_p * I_u,

    # Subcutaneous insulin
    D(Isc1) ~ -(k_d + k_a1) * Isc1 + U_i_u,
    D(Isc2) ~ k_d * Isc1 - k_a2 * Isc2,

    # Oral glucose absorption, three compartments. Gastric emptying is the
    # CONSTANT k_max here; S2008 makes it a nonlinear function of stomach
    # contents, which is one of the specific simplifications making this
    # :approximate.
    D(Qsto1) ~ -k_max * Qsto1 + D_g_u,
    D(Qsto2) ~ -k_max * Qsto2 + k_max * Qsto1,
    D(Qgut)  ~ -k_abs * Qgut + k_max * Qsto2,
]

@named UVAPadova_approx = System(uva_eqs, t)
UVAPadovaModel_sys = mtkcompile(UVAPadova_approx; inputs = [U_i_u, D_g_u])
const UVAPadovaTrace = trace_states(UVAPadova_approx, UVAPadovaModel_sys)

"""
    UVAPadovaModel(patient_params::NamedTuple = NamedTuple())

Structural approximation of the UVA/Padova S2008 core. **Not the published
simulator** — see this file's header. `:approximate` in `MODEL_REGISTRY`.

Twelve states, glucose in mg/dL, observable named `:G_u`, inputs named
`:U_i_u`/`:D_g_u` — deliberately unlike both Hovorka and Bergman, so a
combination sweep actually tests that nothing binds to another model's
names by coincidence.

Simulator-capable and design-capable: as a wiring exercise it is fine in
either role. That says nothing about physiological validity.
"""
struct UVAPadovaModel{P<:NamedTuple} <: AbstractModel
    sys::System
    trace::ModelStateTrace
    patient_params::P
end

UVAPadovaModel(patient_params::NamedTuple = NamedTuple()) =
    UVAPadovaModel(UVAPadovaModel_sys, UVAPadovaTrace, patient_params)

is_simulator_capable(::UVAPadovaModel) = true
is_design_capable(::UVAPadovaModel) = true

state_names(m::UVAPadovaModel) = m.trace.post_simplify_states
control_input_names(::UVAPadovaModel) = [:U_i_u]
disturbance_input_names(::UVAPadovaModel) = [:D_g_u]
nonnegative_states(::UVAPadovaModel) = registry_model(:uva_padova).nonnegative_states
glucose_units(::UVAPadovaModel) = registry_model(:uva_padova).glucose_units
insulin_units(::UVAPadovaModel) = registry_model(:uva_padova).insulin_units
meal_units(::UVAPadovaModel) = registry_model(:uva_padova).meal_units
state_scales(::UVAPadovaModel) = registry_model(:uva_padova).state_scales

const UVA_STATE_SYMS = Dict{Symbol,Any}(
    :Gp => Gp, :Gt => Gt, :Il => Il, :Ip_u => Ip_u, :I_1 => I_1, :I_d => I_d,
    :X_u => X_u, :Isc1 => Isc1, :Isc2 => Isc2,
    :Qsto1 => Qsto1, :Qsto2 => Qsto2, :Qgut => Qgut)
const UVA_INPUT_SYMS = Dict{Symbol,Any}(:U_i_u => U_i_u, :D_g_u => D_g_u)
const UVA_PARAM_SYMS = Dict{Symbol,Any}(
    :BW_u => BW_u, :V_Gu => V_Gu, :V_Iu => V_Iu, :k_1 => k_1, :k_2 => k_2,
    :m_1 => m_1, :m_2 => m_2, :m_4 => m_4, :k_max => k_max, :k_abs => k_abs,
    :f_bio => f_bio, :kp_1 => kp_1, :kp_2 => kp_2, :kp_3 => kp_3, :k_i => k_i,
    :k_p => k_p, :V_m0 => V_m0, :V_mx => V_mx, :K_m0 => K_m0, :k_d => k_d,
    :k_a1 => k_a1, :k_a2 => k_a2, :F_cns => F_cns)
const UVA_PARAM_DEFAULTS = Dict{Symbol,Float64}(
    :BW_u => 70.0, :V_Gu => 1.88, :V_Iu => 0.05, :k_1 => 0.065, :k_2 => 0.079,
    :m_1 => 0.190, :m_2 => 0.484, :m_4 => 0.194, :k_max => 0.0558, :k_abs => 0.057,
    :f_bio => 0.90, :kp_1 => 2.70, :kp_2 => 0.0021, :kp_3 => 0.009, :k_i => 0.0079,
    :k_p => 0.0331, :V_m0 => 2.50, :V_mx => 0.047, :K_m0 => 225.59, :k_d => 0.0164,
    :k_a1 => 0.0018, :k_a2 => 0.0182, :F_cns => 1.0)

function _uva_param_map(patient_params::NamedTuple)
    merged = merge(UVA_PARAM_DEFAULTS, Dict{Symbol,Any}(pairs(patient_params)))
    return Dict{Any,Float64}(UVA_PARAM_SYMS[k] => Float64(v)
                             for (k, v) in merged if haskey(UVA_PARAM_SYMS, k))
end

_uva_u0_map(m::UVAPadovaModel, x::AbstractVector{<:Real}) =
    Dict{Any,Float64}(UVA_STATE_SYMS[s] => Float64(x[i])
                      for (i, s) in pairs(state_names(m)))

function advance(model::UVAPadovaModel, x::AbstractVector{<:Real},
                  u::AbstractVector{<:Real}, d::AbstractVector{<:Real},
                  t::Real, dt::Real)
    p = _uva_param_map(model.patient_params)
    cn, dn = control_input_names(model), disturbance_input_names(model)
    length(u) == length(cn) || throw(DimensionMismatch(
        "expected $(length(cn)) control input(s) $cn, got $(length(u))"))
    length(d) == length(dn) || throw(DimensionMismatch(
        "expected $(length(dn)) disturbance input(s) $dn, got $(length(d))"))
    for (i, s) in pairs(cn); p[UVA_INPUT_SYMS[s]] = Float64(u[i]); end
    for (i, s) in pairs(dn); p[UVA_INPUT_SYMS[s]] = Float64(d[i]); end
    prob = ODEProblem(model.sys, merge(_uva_u0_map(model, x), p),
                       (float(t), float(t) + float(dt)))
    sol = solve(prob, Tsit5(); save_everystep = false, save_start = false)
    return Vector{Float64}(sol.u[end])
end

observable_names(m::UVAPadovaModel) = vcat(state_names(m), [:G_u, :I_u])

function observable_value(m::UVAPadovaModel, sym::Symbol, x::AbstractVector{<:Real})
    names = state_names(m)
    i = findfirst(==(sym), names)
    i === nothing || return Float64(x[i])
    p = _uva_param_map(m.patient_params)
    if sym === :G_u
        return Float64(x[findfirst(==(:Gp), names)]) / p[UVA_PARAM_SYMS[:V_Gu]]
    elseif sym === :I_u
        return Float64(x[findfirst(==(:Ip_u), names)]) / p[UVA_PARAM_SYMS[:V_Iu]]
    end
    throw(ArgumentError(
        "model $(typeof(m)) has no observable :$sym; it has $(observable_names(m))"))
end
