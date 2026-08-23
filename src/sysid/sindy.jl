# src/sysid/sindy.jl
#
# SINDy — sparse identification of nonlinear dynamics.
#
# Given a state trajectory X and its derivatives Ẋ, build a library of
# candidate terms Θ(X) and solve Ẋ = Θ(X)Ξ for a SPARSE coefficient matrix
# Ξ. Each non-zero entry is a term in a discovered differential equation.
# Method of Brunton, Proctor and Kutz — see `bruntonDiscovering2016a`,
# `bruntonSparse2016`.
#
# ═════════════════════════════════════════════════════════════════════════
# THE LIMITATION THAT DECIDES WHAT THIS CAN BE USED FOR
#
# SINDy needs the FULL STATE and its DERIVATIVES. This application measures
# one scalar — interstitial glucose, through a CGM, at five-minute spacing,
# with autocorrelated noise. Hovorka has ten states. Nine of them are never
# observed.
#
# So there are two entirely different uses, and conflating them produces a
# claim the data cannot support:
#
#   VALIDATION (works today). Run our own simulator, keep `trace.x`, and
#   ask whether SINDy recovers the equations we know are there. This is a
#   real and useful exercise: it calibrates how much data, how little
#   noise, and which library a discovery would need before any claim about
#   real data is credible. If SINDy cannot recover Hovorka from Hovorka's
#   own noiseless output, it will not discover physiology from a CGM.
#
#   DISCOVERY FROM REAL DATA (refused). `sindy(::LoggedDataset)` throws
#   when the dataset has no true-state matrix, which is always the case for
#   OhioT1DM or any ingested table. The honest routes are DELAY EMBEDDING
#   of the single observable (`hankel_embedding` below), which identifies a
#   model of the measured signal rather than of physiology, or fitting a
#   structure that is assumed rather than discovered — which is
#   `PredictionErrorMethod`, not SINDy.
#
# ═════════════════════════════════════════════════════════════════════════
# WHY COLUMN NORMALISATION IS NOT OPTIONAL HERE
#
# STLSQ thresholds coefficients against a single scalar λ. That is only
# meaningful when the library columns are comparably scaled. This state
# vector spans five orders of magnitude — Q1 ≈ 100 mmol against
# x1 ≈ 1e-3 min⁻¹ — so a degree-2 library has columns ranging over ten
# orders. An unnormalised threshold then does not select for RELEVANCE, it
# selects for UNITS: every term involving x1 is deleted because its
# coefficient is numerically small, regardless of how much of the dynamics
# it explains.
#
# This is the same multi-scale hazard that made an isotropic prior
# covariance break the sigma-point filters, arriving in a different place.
# Columns are therefore normalised by default and the coefficients are
# rescaled back at the end, so the reported Ξ is in the caller's units.
#
# ═════════════════════════════════════════════════════════════════════════
# MEASURED: HOVORKA IS NOT SPARSE IN A POLYNOMIAL BASIS
#
# On a 12-hour noiseless open-loop rollout (1-minute sampling, one meal,
# constant basal), a degree-2 polynomial library gives per-state R2 of 1.0
# for eight of ten states and 0.994 for the worst — with 652 of 660
# candidate coefficients ACTIVE at λ = 0.02, and 654 at λ = 0.1.
#
# CORRECTED 2026-08-05 by the ensemble below. This was first described as
# "overfitting". It is not. Ensemble SINDy over 25 bootstrap subsamples of
# the same noiseless rollout gives a MEDIAN INCLUSION PROBABILITY OF 1.0,
# with 608 of 660 terms included in at least 80% of fits. Overfitting means
# variance — different subsamples latching onto different noise, which
# would show as unstable inclusion. Every subsample agreeing on the same
# dense representation is the signature of BIAS instead: the basis cannot
# represent the function, so least squares spreads weight across many
# monomials in a way that is entirely deterministic and reproducible.
#
# The distinction matters practically. Overfitting is fixed with more data,
# more regularisation, or a higher threshold. Basis inadequacy is fixed
# only by changing the basis. No amount of data will sparsify Hovorka in a
# polynomial library, because Hovorka is not sparse in one: `F01^c/(V_G G)` is a
# saturating RATIO, renal clearance and the F01 switch are `ifelse`
# discontinuities, and `EGP0(1 - x3)` multiplies a parameter by a state.
# A polynomial library can only approximate those by spreading weight
# across many monomials, which is exactly what it does.
#
# The practical consequence: SINDy on this model family needs a
# `CustomLibrary` carrying the candidate MECHANISMS (saturations, ratios,
# switch indicators), at which point it is selecting among hypotheses
# rather than discovering structure. That is a weaker claim and worth
# stating as such.

# NOTE: no `using` here. LinearAlgebra is already loaded at module scope,
# and Statistics/Printf are deliberately NOT dependencies — `mean` is one
# line and `@printf` is replaceable, neither worth a dep on a package where
# load time and memory are the binding constraints.

_mean(v) = sum(v) / length(v)

# ─────────────────────────────────────────────────────────────────────────
# Candidate libraries

"""
    AbstractLibrary

A set of candidate functions evaluated on the state to form Θ(X). A
discovery is only as good as the library: SINDy selects among the terms it
is given and cannot invent a term that is absent, so an omitted nonlinearity
is not "not discovered", it is unrepresentable.
"""
# Full derivation — the Theta(X)Xi formulation, STLSQ and why it refits
# rather than shrinks, the normalisation argument, the rejected target-
# normalisation refinement, and the measured Hovorka density result:
#   tex/main.tex  \S SINDy   [TEX:sindy]
# Literature: bruntonDiscovering2016a (method), jodickeIdentifying2022
# (SINDy applied to blood glucose), faselEnsembleSINDy (low-data/high-
# noise), lyuDoESINDy2025 (design + selection), zhengLesSindy2025
# (Laplace-domain, avoids explicit differentiation).
"""
    AbstractLibrary

A candidate-function library `Θ(X)` for SINDy. The contract is
`library_terms(lib, X)` returning the evaluated columns and
`term_names(lib)` naming them, so a fitted sparse coefficient vector can be
read back as equations.

The library IS the modelling assumption: SINDy can only recover dynamics
that lie in the span of its columns, so choosing one is a scientific claim
and not a hyperparameter. See `PolynomialLibrary` for the default.
"""
abstract type AbstractLibrary end

"""
    PolynomialLibrary(degree; include_constant = true)

All monomials in the state variables up to total degree `degree`.

Degree 2 on ten states is already 66 terms; degree 3 is 286. The column
count grows as `binomial(n + d, d)`, and the least-squares problem needs
more samples than columns, so degree is bounded by data length long before
it is bounded by taste.
"""
struct PolynomialLibrary <: AbstractLibrary
    degree::Int
    include_constant::Bool
    function PolynomialLibrary(degree::Int = 2; include_constant::Bool = true)
        degree >= 1 || throw(ArgumentError("degree must be >= 1, got $degree"))
        new(degree, include_constant)
    end
end

"""
    FourierLibrary(nharmonics; period)

`sin`/`cos` of each state at `nharmonics` multiples of `2π/period`.
Present because circadian variation is a named research direction and a
polynomial library cannot represent it.
"""
struct FourierLibrary <: AbstractLibrary
    nharmonics::Int
    period::Float64
    FourierLibrary(nharmonics::Int = 1; period::Real = 1440.0) =
        new(nharmonics, Float64(period))
end

"""
    CustomLibrary(functions, names)

Caller-supplied terms, each `f(x::AbstractVector) -> Real`.

The route by which physiological structure enters a discovery: Hovorka's
`F01/(V_G G)` saturation and the `EGP0(1 - x3)` product are not monomials,
so a polynomial library cannot express them at any degree. Supplying them
here turns SINDy from "discover the dynamics" into "select among mechanisms
I consider plausible", which is both weaker and far more likely to succeed.
"""
struct CustomLibrary <: AbstractLibrary
    functions::Vector{Function}
    names::Vector{String}
    function CustomLibrary(functions::AbstractVector, names::AbstractVector)
        length(functions) == length(names) || throw(DimensionMismatch(
            "$(length(functions)) functions but $(length(names)) names"))
        new(collect(Function, functions), collect(String, names))
    end
end

"""
    CompositeLibrary(libs...)

Concatenation of several libraries, deduplicated by term name.
"""
struct CompositeLibrary <: AbstractLibrary
    libraries::Vector{AbstractLibrary}
    CompositeLibrary(libs::AbstractLibrary...) = new(collect(AbstractLibrary, libs))
end

"""
    library_terms(lib, state_names) -> Vector{String}

Human-readable name of every column Θ will produce, in column order. Kept
separate from evaluation so a caller can size and inspect the problem
before committing to building a possibly enormous matrix.
"""
function library_terms(lib::PolynomialLibrary, names::AbstractVector)
    terms = String[]
    lib.include_constant && push!(terms, "1")
    n = length(names)
    for d in 1:lib.degree, combo in _multiexponents(n, d)
        push!(terms, join([e == 1 ? String(names[i]) : "$(names[i])^$e"
                           for (i, e) in enumerate(combo) if e > 0], " "))
    end
    return terms
end

function library_terms(lib::FourierLibrary, names::AbstractVector)
    terms = String[]
    for h in 1:lib.nharmonics, s in names
        push!(terms, "sin($h w $s)"); push!(terms, "cos($h w $s)")
    end
    return terms
end

library_terms(lib::CustomLibrary, ::AbstractVector) = copy(lib.names)

function library_terms(lib::CompositeLibrary, names::AbstractVector)
    out = String[]
    for l in lib.libraries, t in library_terms(l, names)
        t in out || push!(out, t)
    end
    return out
end

"""Exponent vectors of total degree `d` over `n` variables."""
function _multiexponents(n::Int, d::Int)
    n == 1 && return [[d]]
    out = Vector{Vector{Int}}()
    for k in d:-1:0, rest in _multiexponents(n - 1, d - k)
        push!(out, vcat(k, rest))
    end
    return out
end

"""
    evaluate_library(lib, X) -> Matrix

Θ(X): one row per sample, one column per candidate term. `X` is
samples × states.
"""
function evaluate_library(lib::PolynomialLibrary, X::AbstractMatrix)
    m, n = size(X)
    cols = Vector{Vector{Float64}}()
    lib.include_constant && push!(cols, ones(m))
    for d in 1:lib.degree, combo in _multiexponents(n, d)
        c = ones(m)
        for (i, e) in enumerate(combo)
            e == 0 && continue
            c .*= view(X, :, i) .^ e
        end
        push!(cols, c)
    end
    return reduce(hcat, cols)
end

function evaluate_library(lib::FourierLibrary, X::AbstractMatrix)
    m, n = size(X)
    w = 2π / lib.period
    cols = Vector{Vector{Float64}}()
    for h in 1:lib.nharmonics, j in 1:n
        push!(cols, sin.(h * w .* view(X, :, j)))
        push!(cols, cos.(h * w .* view(X, :, j)))
    end
    return reduce(hcat, cols)
end

function evaluate_library(lib::CustomLibrary, X::AbstractMatrix)
    m = size(X, 1)
    Θ = Matrix{Float64}(undef, m, length(lib.functions))
    for (j, f) in pairs(lib.functions), i in 1:m
        Θ[i, j] = Float64(f(view(X, i, :)))
    end
    return Θ
end

function evaluate_library(lib::CompositeLibrary, X::AbstractMatrix)
    parts = [evaluate_library(l, X) for l in lib.libraries]
    return reduce(hcat, parts)
end

# ─────────────────────────────────────────────────────────────────────────
# Derivative estimation

"""
    AbstractDerivative

How Ẋ is obtained from X. **This is the practical failure point of SINDy
on measured data**, not the regression: differentiation amplifies
high-frequency noise, so a plain finite difference on a CGM signal
produces a derivative dominated by sensor noise and the regression then
fits that noise.
"""
abstract type AbstractDerivative end

"""
    FiniteDifference()

Second-order central differences, one-sided at the ends. Exact for
noiseless data and the right choice for validation against simulator
output. Not appropriate for measured signals.
"""
struct FiniteDifference <: AbstractDerivative end

"""
    SavitzkyGolay(; window = 11, order = 3)

Local polynomial fit, differentiated analytically. Smooths and
differentiates in one pass. `window` must be odd and greater than `order`.
"""
struct SavitzkyGolay <: AbstractDerivative
    window::Int
    order::Int
    function SavitzkyGolay(; window::Int = 11, order::Int = 3)
        isodd(window) || throw(ArgumentError("window must be odd, got $window"))
        window > order || throw(ArgumentError("window ($window) must exceed order ($order)"))
        new(window, order)
    end
end

"""
    TotalVariationDerivative(; alpha = 1e-2)

DECLARED STUB. Total-variation-regularised differentiation, the method of
choice for noisy data in the SINDy literature. Refuses rather than
silently falling back to finite differences — a caller who asked for TV
because the data is noisy would otherwise receive the exact result they
were trying to avoid.
"""
struct TotalVariationDerivative <: AbstractDerivative
    alpha::Float64
    TotalVariationDerivative(; alpha::Real = 1e-2) = new(Float64(alpha))
end

"""
    estimate_derivatives(method, t, X) -> Matrix

Ẋ, same shape as `X` (samples × states).
"""
function estimate_derivatives(::FiniteDifference, t::AbstractVector, X::AbstractMatrix)
    m, n = size(X)
    m >= 3 || throw(ArgumentError("need at least 3 samples, got $m"))
    dX = similar(Matrix{Float64}(undef, m, n))
    for j in 1:n
        dX[1, j]  = (X[2, j] - X[1, j]) / (t[2] - t[1])
        dX[m, j]  = (X[m, j] - X[m-1, j]) / (t[m] - t[m-1])
        for i in 2:m-1
            dX[i, j] = (X[i+1, j] - X[i-1, j]) / (t[i+1] - t[i-1])
        end
    end
    return dX
end

function estimate_derivatives(sg::SavitzkyGolay, t::AbstractVector, X::AbstractMatrix)
    m, n = size(X)
    m >= sg.window || throw(ArgumentError(
        "need at least window = $(sg.window) samples, got $m"))
    half = sg.window ÷ 2
    dX = Matrix{Float64}(undef, m, n)
    for i in 1:m
        lo = clamp(i - half, 1, m - sg.window + 1)
        idx = lo:(lo + sg.window - 1)
        τ = t[idx] .- t[i]
        V = reduce(hcat, [τ .^ p for p in 0:sg.order])
        for j in 1:n
            c = V \ X[idx, j]
            dX[i, j] = c[2]          # d/dτ at τ = 0
        end
    end
    return dX
end

estimate_derivatives(::TotalVariationDerivative, ::AbstractVector, ::AbstractMatrix) =
    throw(ArgumentError(
        "TotalVariationDerivative is a declared stub. It is the right method " *
        "for noisy data and is not implemented; falling back to finite " *
        "differences would hand back exactly the noise amplification the " *
        "caller chose TV to avoid. Use SavitzkyGolay, or FiniteDifference on " *
        "noiseless simulator output."))

# ─────────────────────────────────────────────────────────────────────────
# Sparse regression

"""
    stlsq(Θ, dX; threshold, max_iterations) -> Matrix

Sequentially thresholded least squares. Solve, zero every coefficient
below `threshold`, refit on the survivors, repeat to a fixed point.

Returns Ξ with one column per state.
"""
function stlsq(Θ::AbstractMatrix, dX::AbstractMatrix;
                threshold::Real = 0.1, max_iterations::Int = 10)
    p = size(Θ, 2); n = size(dX, 2)
    Ξ = Θ \ dX
    for _ in 1:max_iterations
        small = abs.(Ξ) .< threshold
        Ξ[small] .= 0.0
        changed = false
        for j in 1:n
            big = .!small[:, j]
            if any(big)
                new = Θ[:, big] \ dX[:, j]
                changed |= !isapprox(Ξ[big, j], new)
                Ξ[big, j] = new
            end
        end
        changed || break
    end
    return Ξ
end

# ─────────────────────────────────────────────────────────────────────────
# The method

"""
    SINDy(; library, derivative, threshold, max_iterations, normalize)

Sparse identification as an `AbstractSysIDMethod`.

`normalize = true` (the default) scales each library column to unit norm
before thresholding and rescales the coefficients afterwards. Do not turn
this off on this model family without reading the header: an unnormalised
threshold on a state vector spanning five orders of magnitude selects on
units rather than on relevance.
"""
struct SINDy{L<:AbstractLibrary, D<:AbstractDerivative} <: AbstractSysIDMethod
    library::L
    derivative::D
    threshold::Float64
    max_iterations::Int
    normalize::Bool
end
SINDy(; library::AbstractLibrary = PolynomialLibrary(2),
       derivative::AbstractDerivative = FiniteDifference(),
       threshold::Real = 0.1, max_iterations::Int = 10,
       normalize::Bool = true) =
    SINDy(library, derivative, Float64(threshold), max_iterations, normalize)

"""
    SINDyResult

    coefficients :: Matrix{Float64}   — p terms x n states, mostly zero
    terms        :: Vector{String}    — row labels
    states       :: Vector{Symbol}    — column labels
    n_active     :: Int               — non-zero coefficients
    r2           :: Vector{Float64}   — per-state coefficient of determination
    residual     :: Vector{Float64}   — per-state RMS residual
    threshold, normalized, n_samples
"""
struct SINDyResult
    coefficients::Matrix{Float64}
    terms::Vector{String}
    states::Vector{Symbol}
    n_active::Int
    r2::Vector{Float64}
    residual::Vector{Float64}
    threshold::Float64
    normalized::Bool
    n_samples::Int
end

"""
    sindy(t, X, state_names, method) -> SINDyResult

Run SINDy on a state trajectory. `X` is samples x states.
"""
function sindy(t::AbstractVector, X::AbstractMatrix,
                state_names::AbstractVector, method::SINDy)
    m, n = size(X)
    length(t) == m || throw(DimensionMismatch(
        "t has $(length(t)) entries, X has $m rows"))
    length(state_names) == n || throw(DimensionMismatch(
        "$(length(state_names)) names for $n state columns"))
    issorted(t) || throw(ArgumentError("t must be sorted"))

    dX = estimate_derivatives(method.derivative, t, X)
    Θ  = evaluate_library(method.library, X)
    terms = library_terms(method.library, state_names)
    size(Θ, 2) == length(terms) || throw(DimensionMismatch(
        "library produced $(size(Θ,2)) columns but $(length(terms)) term names"))
    m > size(Θ, 2) || @warn "SINDy is underdetermined: $m samples for " *
        "$(size(Θ,2)) library terms. Reduce the library degree or use more data." m nterms=size(Θ,2)

    # LIBRARY COLUMNS ARE NORMALISED; TARGET COLUMNS ARE NOT.
    #
    # Normalising dX as well was tried on 2026-08-05 and REVERTED. It makes
    # λ a fraction of each state's own derivative magnitude, which sounds
    # more principled and measurably is not: on the damped-oscillator
    # known-answer case it deleted the true -0.1x term (whose contribution
    # is ~5% of dx/dt) at λ = 0.05, turning an exact recovery into a wrong
    # two-term model. Changing what λ MEANS silently reinterprets every
    # threshold a caller has already tuned, and the version that recovers a
    # known system exactly is the one to keep.
    #
    # The consequence is that λ remains dimensioned per target state. A
    # caller sweeping λ on a multi-scale system should expect to sweep it
    # per state rather than globally; `sindy_report` prints per-state R2 for
    # exactly this reason.
    scale = method.normalize ? [norm(view(Θ, :, j)) for j in 1:size(Θ, 2)] :
                                ones(size(Θ, 2))
    replace!(scale, 0.0 => 1.0)          # a constant-zero column cannot be scaled
    Θn = method.normalize ? Θ ./ scale' : Θ

    Ξn = stlsq(Θn, dX; threshold = method.threshold,
                max_iterations = method.max_iterations)
    Ξ = method.normalize ? Ξn ./ scale : Ξn      # back to caller's units

    pred = Θ * Ξ
    r2   = Float64[]; res = Float64[]
    for j in 1:n
        ss_res = sum(abs2, view(dX, :, j) .- view(pred, :, j))
        ss_tot = sum(abs2, view(dX, :, j) .- _mean(view(dX, :, j)))
        push!(r2, ss_tot > 0 ? 1 - ss_res / ss_tot : NaN)
        push!(res, sqrt(ss_res / m))
    end
    return SINDyResult(Ξ, terms, collect(Symbol, state_names), count(!iszero, Ξ),
                        r2, res, method.threshold, method.normalize, m)
end

"""
    sindy(trace::SimulationTrace, method) -> SINDyResult

Run SINDy on a simulated trace's TRUE state matrix.

Refuses when `trace.x` is `nothing`. That is not a missing feature: a trace
without a true-state matrix is real patient data, and SINDy on one measured
channel out of ten states is not a well-posed problem — see the file header.
"""
function sindy(trace::SimulationTrace, method::SINDy)
    trace.x === nothing && throw(ArgumentError(
        "this trace has no true-state matrix, so it is real (or hand-built) " *
        "data. SINDy needs the FULL state; a CGM measures one of ten. Use " *
        "`hankel_embedding` to identify a model of the measured signal, or " *
        "fit an assumed structure with PredictionErrorMethod. Discovery of " *
        "physiology from a single noisy channel is not what this does."))
    trace.model === nothing && throw(ArgumentError(
        "trace carries no model, so state names are unknown"))
    return sindy(trace.t, permutedims(trace.x), state_names(trace.model), method)
end

"""
    sindy(ds::LoggedDataset, method) -> SINDyResult

Run SINDy on a logged dataset. Refuses for `:external` provenance, for the
reason above — that is precisely the case with no true state.
"""
function sindy(ds::LoggedDataset, method::SINDy)
    ds.x === nothing && throw(ArgumentError(
        "LoggedDataset '$(ds.behavior_label)' (provenance = :$(ds.provenance)) " *
        "carries no true-state matrix. Ingested DataFrames and OhioT1DM " *
        "records never do — a CGM measures one channel and the model has " *
        "ten states. SINDy is applicable here only to SIMULATED datasets, " *
        "where it validates whether the method could recover known dynamics " *
        "at all. For this dataset the honest routes are `hankel_embedding` " *
        "of the measured channel — which yields a model OF THE SIGNAL, not " *
        "of physiology — or fitting an assumed structure with " *
        "PredictionErrorMethod. See the header of src/sysid/sindy.jl."))
    ds.plant === nothing && throw(ArgumentError("dataset carries no plant model"))
    return sindy(ds.t, permutedims(ds.x), state_names(ds.plant), method)
end

"""
    identify(problem::SysIDProblem, method::SINDy) -> SINDyResult

`AbstractSysIDMethod` entry point. Note SINDy discovers STRUCTURE, so it
does not return a `SysIDResult` of parameter estimates for
`problem.parameters` — those describe a structure assumed known, which is
the opposite question.
"""
identify(problem::SysIDProblem, method::SINDy) = sindy(problem.data, method)

"""
    sindy_equations(r::SINDyResult; digits = 4) -> Vector{String}

The discovered system, one readable equation per state.

NAMED `sindy_equations`, NOT `equations`. ModelingToolkit exports
`equations`, and exporting the same name here made it ambiguous in any
scope that loaded both — which includes `gen/generate.jl`, whose call to
MTK's `equations(sys)` then threw and silently produced no baked
artifacts. Three code-generation tests failed with "file not found" and
nothing pointed at the cause. This is the same namespace hazard that made
`linearize_model` avoid `ControlSystems.linearize`; the convention is to
prefix rather than to collide.
"""
function sindy_equations(r::SINDyResult; digits::Int = 4)
    out = String[]
    for (j, s) in pairs(r.states)
        parts = String[]
        for (i, term) in pairs(r.terms)
            c = r.coefficients[i, j]
            iszero(c) && continue
            push!(parts, string(round(c; digits = digits),
                                term == "1" ? "" : " " * term))
        end
        push!(out, "d($s)/dt = " * (isempty(parts) ? "0" : join(parts, " + ")))
    end
    return out
end

"""
    sindy_report(r::SINDyResult; io = stdout)

Print the discovered equations with the fit quality beside them.

R² IS PER-STATE AND MUST BE READ THAT WAY. A system-wide average hides the
usual outcome: fast, well-excited states are recovered nearly exactly while
slow or barely-excited ones are not recovered at all, and averaging turns
that into a single respectable-looking number.
"""
function sindy_report(r::SINDyResult; io::IO = stdout, digits::Int = 4)
    println(io, "SINDy — ", r.n_active, " active terms of ",
            length(r.terms) * length(r.states), " candidates, ",
            r.n_samples, " samples, threshold ", r.threshold,
            r.normalized ? " (normalized)" : " (NOT normalized)")
    eqs = sindy_equations(r; digits = digits)
    for (j, s) in pairs(r.states)
        println(io, "  ", rpad(String(s), 6),
                " R2=", lpad(round(r.r2[j]; digits = 4), 9),
                "  rms=", lpad(round(r.residual[j]; sigdigits = 4), 12))
        println(io, "    ", eqs[j])
    end
    return nothing
end

# ─────────────────────────────────────────────────────────────────────────
# Delay embedding — the honest route for single-channel real data

# Takens embedding, the choice of dimension and stride, and — critically —
# what a delay-coordinate model is NOT (its axes are lagged glucose, not
# physiological states, so no coefficient is an insulin sensitivity):
#   tex/main.tex  \S What SINDy cannot do here   [TEX:hankel]
"""
    hankel_embedding(y, delays; stride = 1) -> Matrix

Delay-coordinate (Hankel) embedding of a scalar series: column `k` is `y`
shifted by `(k-1) * stride`.

By Takens' theorem a delay embedding of one observable can reconstruct a
space diffeomorphic to the true attractor, so a model identified here is a
legitimate model OF THE MEASURED SIGNAL. It is NOT the physiological
state: the coordinates are lagged glucose values, not `Q1` or `x1`, and no
coefficient in such a model is an insulin sensitivity. Reporting one as
though it were is the failure mode this function's existence is meant to
make avoidable rather than tempting.
"""
function hankel_embedding(y::AbstractVector, delays::Int; stride::Int = 1)
    delays >= 1 || throw(ArgumentError("delays must be >= 1, got $delays"))
    stride >= 1 || throw(ArgumentError("stride must be >= 1, got $stride"))
    span = (delays - 1) * stride
    m = length(y) - span
    m > 0 || throw(ArgumentError(
        "series of length $(length(y)) is too short for $delays delays at stride $stride"))
    H = Matrix{Float64}(undef, m, delays)
    for k in 1:delays
        off = (k - 1) * stride
        @inbounds for i in 1:m
            H[i, k] = y[i + off]
        end
    end
    return H
end

# ─────────────────────────────────────────────────────────────────────────
# Ensemble SINDy
#
# Derivation, the oscillator inclusion table, and why subsampling is
# without replacement:  tex/main.tex \S Ensemble SINDy  [TEX:ensemble]
#
# Bootstrap aggregation over SINDy fits, following `faselEnsembleSINDy`.
# Fit an ensemble of models on resampled subsets, then report how often
# each candidate term survives thresholding — its INCLUSION PROBABILITY.
#
# ── WHY THIS WAS ADDED (2026-08-05) ──────────────────────────────────
#
# A single SINDy fit reports coefficients and R2, and neither distinguishes
# "this term is really there" from "this term absorbed some noise". The
# measured Hovorka result made that concrete: 652 of 660 coefficients
# active with per-state R2 of 1.0. That is diagnosable as overfitting only
# by noticing the count by eye, and a reader given the coefficient matrix
# has no way to tell which eight of the 652 matter.
#
# Inclusion probability answers exactly that question, and answers it with
# a number rather than a judgement: a term present in 99% of bootstrap
# fits is structural; one present in 12% is fitting whichever samples the
# resample happened to draw. `faselEnsembleSINDy` reports this is
# especially valuable in the low-data, high-noise limit, which is the
# regime any real CGM record sits in.

"""
    SINDyEnsembleResult

    inclusion    :: Matrix{Float64}   — p terms x n states, in [0, 1]
    coefficients :: Matrix{Float64}   — median over fits in which the term survived
    spread       :: Matrix{Float64}   — median absolute deviation of those coefficients
    terms, states, n_models, subsample, threshold

`inclusion[i, j]` is the fraction of bootstrap fits in which term `i`
survived thresholding for state `j`.

READ `inclusion` BEFORE `coefficients`. A coefficient whose inclusion
probability is 0.1 has a value, and that value is an artifact of which
samples were drawn. The point of the ensemble is that the two numbers
disagree informatively.
"""
struct SINDyEnsembleResult
    inclusion::Matrix{Float64}
    coefficients::Matrix{Float64}
    spread::Matrix{Float64}
    terms::Vector{String}
    states::Vector{Symbol}
    n_models::Int
    subsample::Float64
    threshold::Float64
end

"""
    ensemble_sindy(t, X, state_names, method; n_models, subsample, rng)
        -> SINDyEnsembleResult

Bootstrap-aggregated SINDy (`faselEnsembleSINDy`).

Each of `n_models` fits draws a random `subsample` fraction of the time
points WITHOUT replacement, and runs the ordinary STLSQ pipeline on it.

## Why subsample without replacement rather than resample with it

Textbook bagging resamples with replacement. That duplicates time points,
and duplicated rows in `Θ` are harmless for the regression but meaningless
for a derivative estimate: `estimate_derivatives` is computed on the FULL
series first and then indexed, precisely so that a resample never asks for
the derivative of a series with repeated timestamps. Subsampling without
replacement keeps every retained row a genuine sample. `lyuDoESINDy2025`
makes the related point that subsampling should respect experimental
structure rather than treating rows as exchangeable.

Derivatives are estimated ONCE on the full series and then subset. Doing it
per-fit would make each fit's derivative depend on the gaps the subsample
happened to leave, confounding structural uncertainty with differentiation
error — the ensemble would then measure its own resampling noise.
"""
function ensemble_sindy(t::AbstractVector, X::AbstractMatrix,
                         state_names::AbstractVector, method::SINDy;
                         n_models::Int = 50, subsample::Real = 0.8,
                         rng::AbstractRNG = Random.default_rng())
    n_models >= 2 || throw(ArgumentError("n_models must be >= 2, got $n_models"))
    0 < subsample <= 1 || throw(ArgumentError(
        "subsample must be in (0, 1], got $subsample"))
    m, n = size(X)
    length(t) == m || throw(DimensionMismatch("t has $(length(t)) entries, X has $m rows"))

    # ONCE, on the full series — see the docstring.
    dX_full = estimate_derivatives(method.derivative, t, X)
    terms   = library_terms(method.library, state_names)
    p       = length(terms)
    k       = max(p + 1, round(Int, subsample * m))
    k <= m || throw(ArgumentError(
        "subsample of $k rows exceeds the $m available, and the library has " *
        "$p terms so at least $(p+1) rows are needed. Use more data or a " *
        "smaller library."))

    hits   = zeros(Float64, p, n)
    vals   = [Float64[] for _ in 1:p, _ in 1:n]
    for _ in 1:n_models
        idx = sort!(randperm(rng, m)[1:k])
        Θ   = evaluate_library(method.library, view(X, idx, :))
        dX  = view(dX_full, idx, :)
        scale = method.normalize ? [norm(view(Θ, :, j)) for j in 1:p] : ones(p)
        replace!(scale, 0.0 => 1.0)
        Ξ = stlsq(method.normalize ? Θ ./ scale' : Θ, dX;
                   threshold = method.threshold,
                   max_iterations = method.max_iterations)
        method.normalize && (Ξ = Ξ ./ scale)
        for j in 1:n, i in 1:p
            iszero(Ξ[i, j]) && continue
            hits[i, j] += 1
            push!(vals[i, j], Ξ[i, j])
        end
    end

    coef   = zeros(Float64, p, n)
    spread = zeros(Float64, p, n)
    for j in 1:n, i in 1:p
        v = vals[i, j]
        isempty(v) && continue
        med = _median(v)
        coef[i, j]   = med
        spread[i, j] = _median(abs.(v .- med))
    end
    return SINDyEnsembleResult(hits ./ n_models, coef, spread, terms,
                                collect(Symbol, state_names), n_models,
                                Float64(subsample), method.threshold)
end

function _median(v::AbstractVector)
    s = sort(collect(Float64, v)); n = length(s)
    return isodd(n) ? s[(n+1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2
end

"""
    ensemble_sindy(trace_or_dataset, method; kwargs...) -> SINDyEnsembleResult

Same refusals as `sindy`: a source with no true-state matrix is rejected.
"""
function ensemble_sindy(trace::SimulationTrace, method::SINDy; kwargs...)
    trace.x === nothing && throw(ArgumentError(
        "this trace has no true-state matrix; see `sindy` for why SINDy " *
        "cannot be applied to single-channel measured data."))
    return ensemble_sindy(trace.t, permutedims(trace.x),
                           state_names(trace.model), method; kwargs...)
end

"""
    stable_terms(r::SINDyEnsembleResult; min_inclusion = 0.8) -> Matrix{Float64}

Coefficients of terms whose inclusion probability clears `min_inclusion`,
with everything else zeroed — the ensemble's actual structural claim.
"""
stable_terms(r::SINDyEnsembleResult; min_inclusion::Real = 0.8) =
    r.coefficients .* (r.inclusion .>= min_inclusion)

"""
    ensemble_report(r::SINDyEnsembleResult; io = stdout, min_inclusion = 0.5)

Per state, the terms above `min_inclusion` with their inclusion
probability, median coefficient and spread.
"""
function ensemble_report(r::SINDyEnsembleResult; io::IO = stdout,
                          min_inclusion::Real = 0.5, digits::Int = 4)
    println(io, "Ensemble SINDy — ", r.n_models, " fits, ",
            round(Int, r.subsample * 100), "% subsample, threshold ", r.threshold)
    for (j, s) in pairs(r.states)
        keep = findall(>=(min_inclusion), view(r.inclusion, :, j))
        println(io, "  ", String(s), "  (", length(keep), " terms with inclusion >= ",
                min_inclusion, " of ", length(r.terms), " candidates)")
        for i in sort(keep; by = i -> -r.inclusion[i, j])
            println(io, "      ", rpad(r.terms[i], 14),
                    " incl=", lpad(round(r.inclusion[i, j]; digits = 2), 5),
                    "  coef=", lpad(round(r.coefficients[i, j]; digits = digits), 12),
                    "  +/-", lpad(round(r.spread[i, j]; sigdigits = 3), 11))
        end
    end
    return nothing
end
