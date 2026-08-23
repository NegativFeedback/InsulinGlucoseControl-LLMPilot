# src/patients/synthetic_cohort.jl
#
# Virtual-patient generation: a toolset, with the Hovorka/Wilinska
# log-normal approach as ONE generator among several.
#
# ── WHY A TOOLSET RATHER THAN A FUNCTION ─────────────────────────────
#
# "Generate a synthetic patient" hides at least three separable decisions:
# which parameters vary, what distribution they follow, and whether the
# result is physiologically admissible. Different sources answer those
# differently — Wilinska (2010) publishes log-normal distributions fitted to
# a real cohort; a bootstrap over fitted real patients answers the same
# question empirically; a copula preserves correlations the marginals throw
# away. Making the generator a TYPE keeps those comparable instead of
# forcing one into the shape of another.
#
# ── FIDELITY, SAME AS FOR MODELS ─────────────────────────────────────
#
# `HovorkaWilinskaCohort` reproduces the STRUCTURE of the published
# approach — independent log-normal marginals on the insulin-sensitivity
# and kinetic parameters — but NOT its numbers. The published means and
# variances are in the paper's tables and are not reproduced here, because
# transcribing a distribution from memory would produce a cohort that looks
# plausible and is not the published one. The defaults below are marked and
# derived from the model's own nominal values, so a generated cohort is
# usable for exercising a pipeline and NOT citable as a Wilinska cohort.
#
# The `provenance` field on every generator carries that distinction the
# same way `fidelity` does for models: `:approximate` here, `:published`
# once the real tables are entered.
#
# ── LITERATURE ───────────────────────────────────────────────────────
#   [@wilinskaSimulation2010]  the synthetic-cohort parameter distributions
#                              this generator's structure follows. ENTER THE
#                              TABLES from here before reporting any
#                              cohort-level result.
#   [@manUVA2014]              the UVA/Padova cohort-generation strategy —
#                              a different answer to the same question, and
#                              the reason src/models/uva_padova.jl does not
#                              ship a parameter table (see its header).

"""
    AbstractCohortGenerator

How virtual patients are drawn. Implement `sample_params(gen, rng)` to
return a `NamedTuple` of model parameters; everything else — admissibility
screening, `Patient` construction, reproducibility — is shared.
"""
# Log-normal sampling, truncation-by-rejection, and why the rejection
# rate is reported: tex/main.tex [TEX:cohort]
"""    AbstractCohortGenerator

A strategy for drawing virtual-patient parameter sets. Concrete generators
declare a `provenance` so a cohort cannot be described as coming from a
published distribution when it does not.
"""
abstract type AbstractCohortGenerator end

"""
    ParameterSpec(name, median, gsd; lower, upper)

One log-normally distributed parameter.

Parameterized by MEDIAN and GEOMETRIC standard deviation rather than by the
mean and sd of the underlying normal, because that is how physiological
parameter variability is conventionally reported and it keeps the numbers
readable: `gsd = 1.3` means "roughly ±30% multiplicatively".

Log-normal because these are rate constants and sensitivities — strictly
positive, right-skewed, and a normal would put mass on negative values that
are not merely unlikely but meaningless.

`lower`/`upper` truncate the draw. Truncation is REJECTION, not clamping:
clamping piles probability mass onto the bound, which then shows up as an
implausible number of patients sitting exactly at the physiological limit.
"""
struct ParameterSpec
    name::Symbol
    median::Float64
    gsd::Float64
    lower::Float64
    upper::Float64
end

ParameterSpec(name::Symbol, median::Real, gsd::Real; lower = 0.0, upper = Inf) =
    ParameterSpec(name, Float64(median), Float64(gsd), Float64(lower), Float64(upper))

"""
    sample_parameter(spec, rng; max_tries = 100) -> Float64

One truncated log-normal draw. Rejection-samples within the bounds and
errors rather than clamping if the bounds are unreachable — an unreachable
truncation is a specification mistake, and silently returning the boundary
would hide it.
"""
function sample_parameter(spec::ParameterSpec, rng::AbstractRNG; max_tries::Int = 100)
    μ = log(spec.median); σ = log(spec.gsd)
    for _ in 1:max_tries
        v = exp(μ + σ * randn(rng))
        spec.lower <= v <= spec.upper && return v
    end
    throw(ArgumentError(
        "could not draw :$(spec.name) within " *
        "[$(spec.lower), $(spec.upper)] in $max_tries " *
        "tries (median $(spec.median), gsd $(spec.gsd)). The bounds and the distribution " *
        "are inconsistent — clamping instead would pile patients onto the boundary."))
end

"""
    HovorkaWilinskaCohort(; specs, provenance)

Independent log-normal marginals over Hovorka parameters, following the
STRUCTURE of Wilinska et al. (2010).

`provenance` is `:approximate` by default and says so loudly: the defaults
are spreads around this package's own nominal Hovorka values, NOT the
published tables. Set it to `:published` only after entering those tables.

INDEPENDENCE IS AN ASSUMPTION, and a known-wrong one — insulin sensitivity
parameters covary in real cohorts. It is the simplification the marginal
approach makes, and `CopulaCohort` below is where correlation would go.
"""
struct HovorkaWilinskaCohort <: AbstractCohortGenerator
    specs::Vector{ParameterSpec}
    provenance::Symbol
end

"""
    default_hovorka_specs() -> Vector{ParameterSpec}

Spreads around this package's nominal Hovorka values. **Not the published
distributions.** Medians match `HOVORKA_PARAM_DEFAULTS`; the geometric
standard deviations are round numbers chosen to give a visibly varied but
physiologically survivable cohort — enough to exercise a pipeline, not
enough to claim anything.

Only the parameters a virtual patient plausibly differs in are included:
insulin sensitivities, the transport/disposal/EGP rate constants, body
weight, and absorption timing. Structural constants shared across patients
are left alone.
"""
default_hovorka_specs() = [
    ParameterSpec(:BW,    70.0,  1.15; lower = 40.0,   upper = 130.0),
    ParameterSpec(:S_IT,  0.00512, 1.5; lower = 1e-4,  upper = 5e-2),
    ParameterSpec(:S_ID,  0.00082, 1.5; lower = 1e-5,  upper = 1e-2),
    ParameterSpec(:S_IE,  0.052,  1.4;  lower = 5e-3,  upper = 0.5),
    ParameterSpec(:ka1,   0.006,  1.3;  lower = 1e-4,  upper = 0.1),
    ParameterSpec(:ka2,   0.06,   1.3;  lower = 1e-3,  upper = 0.5),
    ParameterSpec(:ka3,   0.03,   1.3;  lower = 1e-3,  upper = 0.5),
    ParameterSpec(:ke,    0.138,  1.2;  lower = 0.01,  upper = 1.0),
    ParameterSpec(:tmaxI, 55.0,   1.25; lower = 20.0,  upper = 180.0),
    ParameterSpec(:tmaxG, 40.0,   1.25; lower = 10.0,  upper = 180.0),
    ParameterSpec(:EGP0,  0.0161, 1.2;  lower = 1e-3,  upper = 0.1),
    ParameterSpec(:F01,   0.0097, 1.2;  lower = 1e-3,  upper = 0.1),
]

HovorkaWilinskaCohort(; specs = default_hovorka_specs(),
                       provenance::Symbol = :approximate) =
    HovorkaWilinskaCohort(specs, provenance)

"""
    sample_params(cohort, rng) -> NamedTuple

Draw one virtual patient's parameter vector from a cohort generator.

Takes an explicit `rng` so a cohort is REPRODUCIBLE from a seed; the
per-parameter distributions live in the generator's specs, not here.
"""
sample_params(g::HovorkaWilinskaCohort, rng::AbstractRNG) =
    NamedTuple(s.name => sample_parameter(s, rng) for s in g.specs)

# ── STUBS: other answers to the same question ────────────────────────
for (T, why) in (
    (:BootstrapCohort,
     "a set of parameter vectors already FITTED to real patients, which this project " *
     "does not have — fitting them is the per-patient identification problem, and " *
     "dual_control/oed_fim.jl decides which parameters can carry a point estimate at all"),
    (:CopulaCohort,
     "a correlation structure between parameters, which independent marginals discard. " *
     "This is the honest upgrade path from HovorkaWilinskaCohort: same marginals, plus " *
     "the covariance real cohorts actually show"),
    (:DallaManCohort,
     "the UVA/Padova cohort-generation strategy of manUVA2014, against a FAITHFUL " *
     "Dalla Man model — src/models/uva_padova.jl is :approximate, so a cohort drawn " *
     "against it would compound two approximations"))
    @eval begin
        # Docstring inside the @eval — these types are metaprogrammed, so
        # there is no textual definition for one to sit above. See the same
        # treatment in control/apid.jl.
        @doc """
            $($T)()

        DECLARED STUB cohort generator. `sample_params` refuses rather than
        falling back to log-normal sampling, which would silently
        substitute a different population model for the one requested.

        Needs: $($why).
        """
        struct $T <: AbstractCohortGenerator end
        sample_params(::$T, ::AbstractRNG) = throw(ArgumentError(
            $("$(T) is a STUB. It needs " * why * ". Implement `sample_params` for it, " *
              "or use HovorkaWilinskaCohort.")))
    end
end

"""
    is_admissible(model_ctor, params; u, d, dt, horizon) -> (Bool, String)

Whether a drawn parameter set produces a usable patient: the model builds,
advances, and stays finite and non-negative over a short unforced horizon.

Screening exists because a marginal draw can be individually plausible and
jointly nonsense — a high insulin sensitivity with slow clearance is a
patient who cannot be controlled by any means, and including them makes a
cohort result say more about the sampler than the controller.

Returns a REASON alongside the verdict, so a high rejection rate is
diagnosable rather than just a slow generator.
"""
function is_admissible(model_ctor, params::NamedTuple;
                        u::Real = 0.0, d::Real = 0.0, dt::Real = 5.0, horizon::Int = 12)
    m = try
        model_ctor(params)
    catch err
        return (false, "model construction failed: $(sprint(showerror, err))")
    end
    names = state_names(m)
    sc = state_scales(m)
    x = isempty(sc) ? ones(length(names)) : [sc[s] for s in names]
    try
        for k in 1:horizon
            x = advance(m, x, [Float64(u)], [Float64(d)], dt * (k - 1), dt)
            all(isfinite, x) || return (false, "non-finite state at step $k")
            any(x .< -1e-6) && return (false, "state went negative at step $k")
        end
    catch err
        return (false, "advance failed: $(sprint(showerror, err))")
    end
    return (true, "ok")
end

"""
    generate_cohort(gen, n; model_ctor, initial_state, rng, screen, max_attempts)
        -> (patients, report)

Draw `n` virtual patients, screening each for admissibility.

Returns the cohort AND a report — attempts, rejections, and rejection
reasons. A generator quietly rejecting 90% of its draws is producing a
cohort from the tail of its own distribution, which is a different cohort
than the one specified, and the only way to notice is to count.

`initial_state` is taken, not derived: mapping parameters to a consistent
initial condition is the same per-patient problem `ohio_patient` declines to
guess at.
"""
function generate_cohort(gen::AbstractCohortGenerator, n::Int;
                          model_ctor = nothing,
                          initial_state::Union{Nothing,Vector{Float64}} = nothing,
                          rng::AbstractRNG = MersenneTwister(0),
                          screen::Bool = true,
                          max_attempts::Int = 20n,
                          id_prefix::AbstractString = "vp")
    n >= 1 || throw(ArgumentError("n must be >= 1, got $n"))
    (screen && model_ctor === nothing) && throw(ArgumentError(
        "screening needs a `model_ctor` to build and advance each candidate. Pass one, " *
        "or `screen = false` to accept every draw unchecked."))

    patients = Patient[]
    reasons = Dict{String,Int}()
    attempts = 0
    while length(patients) < n && attempts < max_attempts
        attempts += 1
        p = sample_params(gen, rng)
        if screen
            ok, why = is_admissible(model_ctor, p)
            if !ok
                reasons[why] = get(reasons, why, 0) + 1
                continue
            end
        end
        x0 = initial_state === nothing ? Float64[] : copy(initial_state)
        push!(patients, Patient("$(id_prefix)$(length(patients) + 1)", p, x0, :synthetic))
    end

    length(patients) == n || @warn """
        Generated only $(length(patients)) of $n requested patients in $attempts attempts.
        A high rejection rate means the cohort you have is drawn from the surviving tail of
        the specified distribution, not from the distribution itself.
        """ rejection_reasons = reasons

    return patients, (requested = n, generated = length(patients), attempts = attempts,
                      rejected = attempts - length(patients),
                      rejection_reasons = reasons,
                      provenance = hasproperty(gen, :provenance) ? gen.provenance : :unknown,
                      generator = nameof(typeof(gen)))
end

"""
    cohort_summary(patients) -> Dict{Symbol,NamedTuple}

Per-parameter min/median/max across a cohort — the cheapest check that a
generator produced spread rather than twelve copies of the median.
"""
function cohort_summary(patients::Vector{Patient})
    isempty(patients) && return Dict{Symbol,NamedTuple}()
    keys_ = collect(propertynames(patients[1].model_params))
    out = Dict{Symbol,NamedTuple}()
    for k in keys_
        vals = sort([Float64(getproperty(p.model_params, k)) for p in patients])
        out[k] = (min = vals[1], median = vals[cld(length(vals), 2)], max = vals[end])
    end
    return out
end
