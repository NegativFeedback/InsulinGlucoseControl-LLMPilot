# src/sysid/mcmc.jl
#
# Bayesian identification of a personalised model — the "twinning" half of
# the digital-twin/replay methodology.
#
# Sampler choice, the log-posterior, and the convergence diagnostics:
#   tex/main.tex [TEX:mcmc-twinning]
#
# ═════════════════════════════════════════════════════════════════════════
# WHAT THIS COMPLETES
#
# \cite{capponReplayBG2023} identifies a personalised model from a
# patient's own data by MCMC (*twin*), then simulates an alternative
# therapy on it (*replay*). This package already had the replay half:
# `ope_report` runs a counterfactual controller against a model. What it
# lacked was any way to obtain a model FITTED TO THAT PATIENT, which is
# exactly what the off-policy `:surrogate` validity tier exists to declare
# — a claim about a model that was never fitted to the subject.
#
# So this does not add a capability so much as promote existing ones.
#
# ═════════════════════════════════════════════════════════════════════════
# THE SAMPLER CHOICE, AND WHAT WAS REJECTED
#
# CHOSEN: adaptive Metropolis \cite{haarioAdaptive2001} — random-walk
# Metropolis–Hastings whose proposal covariance is estimated from the chain
# history, written out in this file with no new dependency.
#
# The reasoning, in order of weight:
#
#  1. THE PROBLEM IS SMALL. Identifying 3–10 physiological parameters from
#     one patient's CGM record is not a regime where sampler sophistication
#     pays. Adaptive Metropolis is more than adequate and its failure modes
#     are well understood.
#
#  2. GRADIENTS ARE NOT CHEAPLY AVAILABLE. The likelihood requires
#     integrating the model over the whole record, through `advance`, which
#     goes through `remake`/`solve` on the symbolic path. HMC and NUTS need
#     ∇log p and would need that differentiated — the same ForwardDiff-
#     through-`solve` friction already documented as unverified in
#     `mpc_common.jl`. Choosing a gradient-free sampler avoids making this
#     file depend on resolving that.
#
#  3. IT IS INSPECTABLE. This package's standard is that everything is
#     rederivable; a reader can check ~40 lines here against the published
#     algorithm. That is worth more than the last few percent of efficiency
#     on a problem this size.
#
#  4. ADDING A DEPENDENCY HAS A REAL COST HERE. The development machine has
#     7.1 GB and the suite has OOM-killed it; every dependency is resolve
#     and precompile time on every install.
#
# REJECTED, and why each is a reasonable choice someone else might make:
#
#   AdvancedMH.jl      The closest alternative and the one to switch to
#                      first. Same algorithm family, better tested, and
#                      brings `AbstractMCMC`'s chain plumbing. Rejected
#                      only for (3) and (4); if this file grows past a few
#                      hundred lines, adopt it instead of extending it.
#   Turing.jl          A full PPL. Excellent, and vastly more than this
#                      needs — the model here is not written as a
#                      probabilistic program and would have to be.
#   AffineInvariantMCMC / emcee-style
#                      Handles badly-scaled posteriors without tuning,
#                      which is genuinely attractive since physiological
#                      parameters span orders of magnitude. Rejected
#                      because the log-parameterisation below addresses the
#                      same problem more simply. Reconsider if adaptation
#                      proves fragile.
#   DRAM               Delayed-rejection adaptive Metropolis; strictly
#                      better acceptance in hard geometries. Worth adding
#                      IF the acceptance-rate diagnostic shows trouble.
#   HMC / NUTS         Best asymptotically, needs gradients — see (2).
#
# ═════════════════════════════════════════════════════════════════════════
# SAMPLING HAPPENS IN LOG SPACE
#
# Physiological parameters are positive and span orders of magnitude, and
# `ParameterSpec` already describes them log-normally (a median and a
# GEOMETRIC standard deviation). Sampling `log θ` therefore (a) keeps every
# proposal positive without rejection at the boundary, (b) makes a single
# proposal covariance appropriate across parameters of very different
# magnitude, and (c) matches the prior's own parameterisation, so the prior
# is a plain Gaussian in the sampled coordinates.
#
# THE JACOBIAN IS NOT OPTIONAL. Changing variables to log θ contributes
# `+ Σ log θ` to the log-posterior. Omitting it silently biases every
# estimate toward small values, and the result would look entirely
# plausible — see `log_posterior`.


# LOCAL STATISTICS HELPERS. `Statistics` is not a dependency of this package
# and adding one for four functions is not worth a resolve on a
# memory-constrained machine — see the sampler-choice note above, which
# rejects dependencies for the same reason. These are the textbook
# definitions; `_cov` is the unbiased sample covariance of the rows.
# `_mean` already exists in sindy.jl and is reused rather than redefined —
# a second definition is a precompilation ERROR in Julia 1.12, not a
# warning, which is a better outcome than two subtly different means.
_var(x) = (n = length(x); n < 2 ? 0.0 : sum(abs2, x .- _mean(x)) / (n - 1))
_median(x) = (y = sort(collect(x)); n = length(y);
              isodd(n) ? y[(n + 1) ÷ 2] : 0.5 * (y[n ÷ 2] + y[n ÷ 2 + 1]))
function _cov(X::AbstractMatrix)
    n, p = size(X)
    n < 2 && return zeros(p, p)
    C = X .- reshape([_mean(@view X[:, j]) for j in 1:p], 1, p)
    return (C' * C) ./ (n - 1)
end

"""
    MCMCTwinning(; n_steps = 5000, n_chains = 4, burn_in = nothing,
                   adapt_after = 200, target_acceptance = 0.234, rng)

Bayesian identification of a personalised model by adaptive Metropolis
\\cite{haarioAdaptive2001}, the twinning step of
\\cite{capponReplayBG2023}.

`n_chains` defaults to 4 because a SINGLE CHAIN CANNOT DIAGNOSE ITSELF: the
Gelman–Rubin statistic compares between-chain and within-chain variance and
is undefined for one chain. A sampler with no convergence diagnostic
produces numbers that look like estimates.

`burn_in` defaults to half of `n_steps`, the usual conservative choice.

`target_acceptance` of 0.234 is the asymptotically optimal rate for
random-walk Metropolis on high-dimensional Gaussian targets. It is a
guideline, not a law — for 3 parameters the optimum is nearer 0.4 — and it
is reported rather than enforced.
"""
struct MCMCTwinning <: AbstractSysIDMethod
    n_steps::Int
    n_chains::Int
    burn_in::Int
    adapt_after::Int
    target_acceptance::Float64
    rng::Random.AbstractRNG
end

function MCMCTwinning(; n_steps::Int = 5000, n_chains::Int = 4,
                       burn_in::Union{Nothing,Int} = nothing,
                       adapt_after::Int = 200,
                       target_acceptance::Real = 0.234,
                       rng::Random.AbstractRNG = Random.default_rng())
    n_steps > 0 || throw(ArgumentError("n_steps must be > 0, got $n_steps"))
    n_chains >= 2 || throw(ArgumentError(
        "n_chains must be >= 2, got $n_chains. A single chain cannot be " *
        "diagnosed: Gelman-Rubin compares between-chain to within-chain " *
        "variance and is undefined for one. Sampling without a convergence " *
        "diagnostic produces numbers that look like estimates."))
    b = burn_in === nothing ? n_steps ÷ 2 : burn_in
    0 <= b < n_steps || throw(ArgumentError(
        "burn_in must be in [0, n_steps), got $b of $n_steps"))
    adapt_after >= 2 || throw(ArgumentError("adapt_after must be >= 2"))
    return MCMCTwinning(n_steps, n_chains, b, adapt_after,
                         Float64(target_acceptance), rng)
end

"""
    log_prior(spec::ParameterSpec, logθ) -> Float64

Log-normal prior evaluated in LOG SPACE, where it is a plain Gaussian:
`logθ ~ Normal(log(median), log(gsd))`.

Returns `-Inf` outside `[lower, upper]`, which is how the bounds enter —
as a hard prior rather than as a rejection rule, so the posterior is a
well-defined density on the constrained region.
"""
function log_prior(spec::ParameterSpec, logθ::Real)
    θ = exp(logθ)
    (θ < spec.lower || θ > spec.upper) && return -Inf
    σ = log(spec.gsd)
    σ > 0 || throw(ArgumentError(
        "ParameterSpec for :$(spec.name) has gsd = $(spec.gsd); a geometric " *
        "standard deviation must be > 1 for the prior to have any width"))
    z = (logθ - log(spec.median)) / σ
    return -0.5 * z^2 - log(σ)
end

"""
    log_likelihood(problem, θ; u, d, x0) -> Float64

Gaussian log-likelihood of the logged glucose series under the model with
parameters `θ`.

The measurement noise scale is taken from the DATA rather than assumed: the
residual standard deviation is profiled out by using its maximum-likelihood
value, which turns the likelihood into `-n/2 * log(RSS)` up to constants.
That avoids inventing a sensor noise level, which would otherwise be a free
parameter smuggled in as a constant.

Returns `-Inf` for any parameter vector that makes the model non-finite —
a diverged integration is not evidence, and returning a large finite number
would let the chain wander into it.
"""
function log_likelihood(problem::SysIDProblem, θ::Dict{Symbol,Float64};
                         u::AbstractVector{<:Real},
                         d::AbstractVector{<:Real} = Float64[],
                         x0::Union{Nothing,Vector{Float64}} = nothing)
    ds = problem.data
    obs = glucose_observable(problem.model)
    haskey(ds.y, obs) || return -Inf
    y = ds.y[obs]
    n = length(y)
    n >= 2 || return -Inf

    m = _remodel(problem.model, θ)
    m === nothing && return -Inf
    x = x0 === nothing ? nominal_state(m) : copy(x0)
    dt = n >= 2 ? (ds.t[2] - ds.t[1]) : 5.0
    dvec = isempty(d) ? zeros(length(disturbance_input_names(m))) : collect(d)

    rss = 0.0
    for k in 1:n
        ŷ = observable_value(m, obs, x)
        isfinite(ŷ) || return -Inf
        rss += (y[k] - ŷ)^2
        k == n && break
        uk = length(u) >= k ? [u[k]] : [zero(eltype(u))]
        x = advance(m, x, uk, dvec, ds.t[k], dt)
        all(isfinite, x) || return -Inf
    end
    rss > 0 || return -Inf
    # Profiled-out noise scale: σ̂² = RSS/n, so the concentrated
    # log-likelihood is -n/2 log(RSS/n) - n/2, and the constant drops.
    return -0.5 * n * log(rss / n)
end

"Rebuild the model with new parameter values, or `nothing` if it refuses."
function _remodel(model::AbstractModel, θ::Dict{Symbol,Float64})
    try
        base = effective_patient_params(model)
        merged = merge(NamedTuple(base), NamedTuple(θ))
        return _reconstruct(model, merged)
    catch
        return nothing
    end
end
_reconstruct(m::AbstractModel, p::NamedTuple) = _model_ctor(m)(p)
function _model_ctor(m::AbstractModel)
    k = model_key(m)
    k === :hovorka    && return baked_hovorka
    k === :bergman    && return baked_bergman
    k === :uva_padova && return baked_uva_padova
    throw(ArgumentError(
        "no constructor known for model key :$k, so parameters cannot be " *
        "varied. MCMC needs to rebuild the model per proposal."))
end

"""
    log_posterior(problem, logθvec; u, d, x0) -> Float64

Log-posterior in the SAMPLED (log) coordinates:

    log p = log-likelihood + Σ log-prior + Σ logθ

THE LAST TERM IS THE JACOBIAN of the change of variables θ = exp(logθ).
Omitting it is the classic error here: it silently reweights the posterior
toward small parameter values, and the resulting estimates look completely
reasonable. It is written as its own term so it cannot be dropped by
accident.
"""
function log_posterior(problem::SysIDProblem, logθvec::Vector{Float64};
                        u, d = Float64[], x0 = nothing)
    names = problem.parameters
    lp = 0.0
    θ = Dict{Symbol,Float64}()
    for (i, nm) in pairs(names)
        spec = get(problem.priors, nm, nothing)
        spec === nothing && throw(ArgumentError(
            "no prior for :$nm. MCMC needs one per parameter — an " *
            "unbounded improper prior on a physiological quantity is not a " *
            "defensible default."))
        lpi = log_prior(spec, logθvec[i])
        isfinite(lpi) || return -Inf
        lp += lpi
        θ[nm] = exp(logθvec[i])
    end
    ll = log_likelihood(problem, θ; u = u, d = d, x0 = x0)
    isfinite(ll) || return -Inf
    return ll + lp + sum(logθvec)      # + Jacobian
end

"""
    gelman_rubin(chains) -> Vector{Float64}

Potential scale reduction factor R̂ per parameter, from a vector of
`(n_kept, n_params)` matrices.

R̂ near 1 indicates the chains have mixed; the conventional threshold is
1.1, and this returns the numbers rather than a verdict so a caller reports
what it saw.
"""
function gelman_rubin(chains::Vector{Matrix{Float64}})
    length(chains) >= 2 || throw(ArgumentError("R̂ needs at least 2 chains"))
    n, p = size(chains[1])
    m = length(chains)
    out = zeros(p)
    for j in 1:p
        means = [_mean(c[:, j]) for c in chains]
        vars  = [_var(c[:, j]) for c in chains]
        W = _mean(vars)
        B = n * _var(means)
        W <= 0 && (out[j] = NaN; continue)
        varplus = (n - 1) / n * W + B / n
        out[j] = sqrt(varplus / W)
    end
    return out
end

"""
    effective_sample_size(chain) -> Float64

ESS for one column, from the initial-positive-sequence estimator: sum
autocorrelations until a pair sums non-positive.

Reported because RAW SAMPLE COUNT IS MEANINGLESS FOR MCMC. Five thousand
highly autocorrelated draws may carry the information of fifty, and a
posterior summarised from them is far less certain than its sample size
suggests.
"""
function effective_sample_size(x::AbstractVector{<:Real})
    n = length(x)
    n < 4 && return Float64(n)
    x̄ = _mean(x); v = _var(x)
    v <= 0 && return Float64(n)
    ρ(k) = sum((x[i] - x̄) * (x[i+k] - x̄) for i in 1:(n-k)) / ((n - k) * v)
    s = 0.0
    k = 1
    while k + 1 < n ÷ 2
        pair = ρ(k) + ρ(k + 1)
        pair <= 0 && break
        s += pair
        k += 2
    end
    return n / (1 + 2s)
end

"""
    identify(problem, method::MCMCTwinning; u, d, x0) -> SysIDResult

Run adaptive Metropolis and summarise the posterior.

IDENTIFIABILITY IS CHECKED FIRST and reported in the result. Sampling
parameters the data cannot determine produces a posterior that is just the
prior, which is not an error and looks exactly like an estimate — the
`identifiability` verdict is the thing that distinguishes them.
"""
function identify(problem::SysIDProblem, method::MCMCTwinning;
                   u::AbstractVector{<:Real},
                   d::AbstractVector{<:Real} = Float64[],
                   x0::Union{Nothing,Vector{Float64}} = nothing)
    names = problem.parameters
    p = length(names)
    p > 0 || throw(ArgumentError("no parameters to identify"))

    ident = identifiability(problem; u = u, d = d, x0 = x0)

    # A parameter with no prior cannot be sampled, and the message says so
    # here rather than surfacing as a `KeyError` from inside the chain.
    for nm in names
        haskey(problem.priors, nm) || throw(ArgumentError(
            "no prior for :$nm. MCMC needs one per parameter — an unbounded " *
            "improper prior on a physiological quantity is not a defensible " *
            "default."))
    end
    start = [log(get(problem.initial, nm, problem.priors[nm].median))
             for nm in names]
    # Initial proposal scale from the PRIOR's own width, which is the only
    # information available before any sampling. A fixed scale would be a
    # guess in units that differ per parameter.
    σ0 = [log(problem.priors[nm].gsd) for nm in names]
    Σ = Matrix(Diagonal((0.1 .* σ0) .^ 2))

    chains = Matrix{Float64}[]
    accepts = Float64[]
    for c in 1:method.n_chains
        # Chains start dispersed, or they cannot diagnose convergence:
        # identical starts make R̂ optimistic regardless of mixing.
        θc = start .+ (c == 1 ? zeros(p) : σ0 .* randn(method.rng, p))
        lp = log_posterior(problem, θc; u = u, d = d, x0 = x0)
        kept = zeros(method.n_steps - method.burn_in, p)
        hist = zeros(method.n_steps, p)
        n_acc = 0
        S = copy(Σ)
        for i in 1:method.n_steps
            L = try
                cholesky(Symmetric(S + 1e-12I)).L
            catch
                Diagonal(sqrt.(max.(diag(S), 1e-12)))
            end
            prop = θc .+ L * randn(method.rng, p)
            lp_prop = log_posterior(problem, prop; u = u, d = d, x0 = x0)
            if log(rand(method.rng)) < lp_prop - lp
                θc, lp = prop, lp_prop
                n_acc += 1
            end
            hist[i, :] = θc
            i > method.burn_in && (kept[i - method.burn_in, :] = θc)
            # HAARIO ADAPTATION: proposal covariance from the chain so far,
            # scaled by 2.38²/p, which is optimal for a Gaussian target.
            # Adaptation starts only after `adapt_after` samples, because a
            # covariance estimated from a handful of correlated points is
            # worse than the prior-derived one it replaces.
            if i >= method.adapt_after && i % 50 == 0
                # NOT broadcast against `I`: a UniformScaling has no
                # length, so `.+ 1e-12I` is a MethodError. The ridge is
                # a matrix addition.
                S = (2.38^2 / p) * _cov(hist[1:i, :]) + 1e-12I
            end
        end
        push!(chains, kept)
        push!(accepts, n_acc / method.n_steps)
    end

    pooled = vcat(chains...)
    est = Dict{Symbol,Float64}()
    for (j, nm) in pairs(names)
        est[nm] = exp(_median(pooled[:, j]))   # median in log space
    end
    rhat = gelman_rubin(chains)
    ess = [effective_sample_size(pooled[:, j]) for j in 1:p]
    # CONVERGENCE NEEDS BOTH DIAGNOSTICS, and this is not pedantry. A first
    # version required only R̂ < 1.1 and reported `converged = true` on a run
    # whose effective sample size was 8.3 — chains that agree with each
    # other while both mixing terribly. R̂ measures agreement BETWEEN chains
    # and says nothing about how much independent information each carries.
    #
    # The ESS floor of 100 per parameter is the common rule of thumb for
    # reporting a posterior median; it is a convention, not a theorem, and
    # is recorded in the diagnostics so a reader can apply their own.
    ess_floor = 100.0
    converged = all(r -> isfinite(r) && r < 1.1, rhat) &&
                all(e -> isfinite(e) && e >= ess_floor, ess)

    return SysIDResult(
        est,
        _cov(pooled),      # covariance in LOG coordinates
        ident,
        :mcmc_adaptive_metropolis,
        converged,
        -_mean(pooled[:, 1]),   # placeholder scalar; see diagnostics
        # PROVENANCE IS NOT "fitted" UNLESS IT CONVERGED. An unconverged
        # chain still returns numbers, and labelling them `:fitted` would
        # let them flow downstream indistinguishable from a good fit.
        converged ? :fitted : :unconverged,
        Dict{Symbol,Any}(
            :sampler            => :adaptive_metropolis,
            :reference          => "haarioAdaptive2001",
            :n_chains           => method.n_chains,
            :n_steps            => method.n_steps,
            :burn_in            => method.burn_in,
            :acceptance         => accepts,
            :target_acceptance  => method.target_acceptance,
            :rhat               => Dict(zip(names, rhat)),
            :ess                => Dict(zip(names, ess)),
            :log_coordinates    => true,
            :ess_floor          => ess_floor,
            :rhat_threshold     => 1.1,
            :identifiability    => ident.verdict))
end
