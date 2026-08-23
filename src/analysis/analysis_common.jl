# src/analysis/analysis_common.jl
#
# Shared vocabulary for the three structural questions in src/analysis/:
# can the input move the state (reachability), can the output see the state
# (observability), can the output pin down the parameters (identifiability).
#
# ── WHY THESE THREE LIVE TOGETHER ────────────────────────────────────
#
# They are not three unrelated tools. Observability is the dual of
# reachability under (A,B,C) -> (A',C',B'), and local structural
# identifiability IS observability of the system augmented with
# theta-dot = 0 \cite{villaverdeStructural2016}. Implementing them apart
# would mean three separately-drifting rank computations, three tolerance
# conventions, and three answers to "what does deficient mean here".
# Sharing `RankAnalysis` means a caller reads all three the same way, and
# the identifiability path literally calls the observability path.
#
# ── EVERY ANSWER IS A RANK, AND EVERY RANK NEEDS A TOLERANCE ─────────
#
# All six cells of {linear, nonlinear} x {reach, observe, identify} reduce
# to "is this matrix full rank". In exact arithmetic that is a yes/no. In
# floating point it is not: an exactly-zero singular value arrives as
# ~1e-16 times the largest, and on a model whose states span five orders
# of magnitude (Hovorka: Q1 ~1e2, x1 ~1e-3) the SVD of an unscaled matrix
# reports whatever the units happened to be. So:
#
#   * rank is computed from the SVD with an explicit relative tolerance
#     \cite{golubMatrix2013}, never from a determinant or a pivoted
#     factorisation;
#   * `tolerance` and the full singular-value spectrum are RETURNED, not
#     consumed internally, because the spectrum is the actual answer and
#     the integer rank is a lossy summary of it;
#   * the caller is told when a verdict was reached at the edge of what
#     the arithmetic supports (`:inconclusive`), rather than being handed
#     a confident integer.
#
# ── A RANK DEFICIENCY IMPLICATES A DIRECTION, NOT A COORDINATE ───────
#
# The null space of an observability matrix is a SUBSPACE. Saying "x3 is
# unobservable" is shorthand that is only literally true when the null
# space happens to align with a coordinate axis. `deficient` is therefore
# a SCREEN — coordinates carrying weight in the null space — and the null
# basis is returned alongside so the real answer is available. This is the
# same caveat `sysid/system_identification.jl` already makes about reading
# the FIM diagonal, and it is made the same way on purpose.

"""
    ANALYSIS_REFERENCES

Method symbol -> (bibtex key, one-line statement of what the method does).

The origin of every algorithm in `src/analysis/`, carried as DATA rather
than as a comment, so that:

  * a `RankAnalysis` prints its own provenance — the citation travels with
    the result to wherever it is reported, instead of living in a source
    file nobody reading the number will open;
  * `test/test_analysis.jl` can assert that every method a report can
    carry has an entry here AND that the key resolves in
    `docs/src/refs.bib`. A method cannot be added without its provenance,
    which is the same "registered != wired" guard the API registry uses.

Keys are in `docs/src/refs.bib` under the analysis section.
"""
const ANALYSIS_REFERENCES = Dict{Symbol,Tuple{String,String}}(
    # ── linear ──
    :kalman_rank =>
        ("kalmanGeneralTheory1960",
         "rank[B AB ... A^(n-1)B] = n; the original controllability rank condition"),
    :kalman_rank_observability =>
        ("kalmanContributions1960",
         "rank[C; CA; ...; CA^(n-1)] = n; observability as the dual of controllability"),
    :pbh =>
        ("hautusControllability1969",
         "rank[A-lambda*I  B] = n at every eigenvalue; names the offending MODE, not just a deficiency"),
    :staircase =>
        ("paigeProperties1981",
         "reachable subspace by orthogonal deflation; the numerically stable replacement for the Kalman matrix"),
    :controllability_gramian =>
        ("moorePrincipalComponent1981",
         "W_c from the Lyapunov equation; a graded measure of how strongly each direction is driven"),
    :observability_gramian =>
        ("moorePrincipalComponent1981",
         "W_o from the dual Lyapunov equation; how strongly each direction shows up in the output"),
    :finite_horizon_gramian =>
        ("vanLoanComputingIntegrals1978",
         "block-matrix-exponential finite-horizon Gramian; valid when A is not Hurwitz"),
    # ── nonlinear ──
    :lie_observability_rank =>
        ("hermannKrenerNonlinear1977",
         "rank of span{d L_f^k h} = n; local weak observability"),
    :lie_algebra_rank =>
        ("sussmannJurdjevicControllability1972",
         "rank of the accessibility distribution from iterated Lie brackets"),
    :empirical_gramian =>
        ("lallSubspace2002",
         "Gramians from simulated trajectories; no linearization, no symbolic differentiation"),
    # ── identifiability ──
    :augmented_observability =>
        ("villaverdeStructural2016",
         "local structural identifiability as observability of the theta-dot = 0 augmented system"),
    :fisher_information =>
        ("moorePrincipalComponent1981",
         "PRACTICAL identifiability from the FIM spectrum; see sysid/system_identification.jl"),
)

"""
    analysis_reference(method) -> (key, description)

Provenance of one analysis method. Errors listing what IS known rather
than returning `nothing`, so a typo in a method symbol cannot silently
produce an uncited result.
"""
function analysis_reference(method::Symbol)
    haskey(ANALYSIS_REFERENCES, method) || throw(ArgumentError(
        "no reference registered for analysis method :$method; known methods: " *
        "$(sort(collect(keys(ANALYSIS_REFERENCES))))"))
    return ANALYSIS_REFERENCES[method]
end

"""
    RankAnalysis

The answer to one structural question, in the one shape all of them share.

- `quantity`  — `:reachability`, `:observability`, `:structural_identifiability`
- `method`    — which algorithm produced it; key into `ANALYSIS_REFERENCES`
- `target`    — the rank that would mean "full"
- `rank`      — the numerical rank actually found
- `singular_values` — the whole spectrum, descending. THE ANSWER; `rank` is
  a lossy summary of it and the gap between consecutive values is what
  tells you whether the cut was clean or arbitrary
- `tolerance` — absolute cut applied to the singular values
- `verdict`   — `:full`, `:deficient`, or `:inconclusive` (the computation
  hit a limit of the arithmetic before it could certify either way)
- `labels`    — names of the coordinates the rank is over: states for
  reachability/observability, parameters for identifiability
- `deficient` — coordinates carrying weight in the null space. A SCREEN;
  see `null_basis` for the actual directions
- `null_basis`— orthonormal basis of the null space, columns in `labels`
  coordinates. Empty when `verdict == :full`
- `detail`    — method-specific extras (uncontrollable eigenvalues, Lie
  order reached, horizon used, ...)
"""
struct RankAnalysis
    quantity::Symbol
    method::Symbol
    target::Int
    rank::Int
    singular_values::Vector{Float64}
    tolerance::Float64
    verdict::Symbol
    labels::Vector{Symbol}
    deficient::Vector{Symbol}
    null_basis::Matrix{Float64}
    detail::NamedTuple
end

"""
    numerical_rank(M; rtol) -> (rank, singular_values, tolerance, null_basis)

Rank of `M` from its SVD, with the tolerance made explicit
\\cite{golubMatrix2013}.

`rtol` is RELATIVE to the largest singular value, which is the only choice
that is invariant to rescaling the whole matrix. It is not invariant to
rescaling individual coordinates, which is why the callers that can scale
(`state_scales`) do so before getting here — an unscaled Hovorka
observability matrix reports the rank of its unit choices.
"""
function numerical_rank(M::AbstractMatrix{<:Real}; rtol::Real = 1e-8)
    isempty(M) && return (0, Float64[], 0.0, zeros(Float64, size(M, 2), 0))
    F = LinearAlgebra.svd(Matrix{Float64}(M); full = true)
    sv = F.S
    smax = isempty(sv) ? 0.0 : maximum(sv)
    tol = Float64(rtol) * max(smax, eps())
    r = count(>(tol), sv)
    # Right singular vectors beyond the rank span the null space of M.
    ncols = size(M, 2)
    nullb = r < ncols ? Matrix{Float64}(F.V[:, (r + 1):ncols]) : zeros(Float64, ncols, 0)
    return (r, collect(Float64, sv), tol, nullb)
end

"""
    _implicated(labels, null_basis; wtol) -> Vector{Symbol}

Which coordinates carry weight in the null space.

A SCREEN, not a decomposition: the null space is a subspace and a
deficiency is generally a COMBINATION of coordinates. A coordinate appears
here when its row of the null basis has norm above `wtol`, which catches
"this one is invisible" and also flags every member of a confounded group
without being able to say which. `null_basis` on the report is the
non-lossy form.
"""
function _implicated(labels::Vector{Symbol}, null_basis::AbstractMatrix{<:Real};
                     wtol::Real = 1e-6)
    size(null_basis, 2) == 0 && return Symbol[]
    n = min(length(labels), size(null_basis, 1))
    return [labels[i] for i in 1:n
            if LinearAlgebra.norm(@view null_basis[i, :]) > wtol]
end

"""
    _rank_analysis(quantity, method, M, labels; target, rtol, wtol, verdict, detail)

Assembles a `RankAnalysis` from the matrix whose rank answers the question.
Every analysis in `src/analysis/` funnels through here so that the
tolerance convention, the null-space screen and the verdict vocabulary are
defined once.
"""
function _rank_analysis(quantity::Symbol, method::Symbol,
                        M::AbstractMatrix{<:Real}, labels::Vector{Symbol};
                        target::Int = length(labels),
                        rtol::Real = 1e-8, wtol::Real = 1e-6,
                        verdict::Union{Nothing,Symbol} = nothing,
                        detail::NamedTuple = NamedTuple())
    analysis_reference(method)   # refuse an uncited method at construction
    r, sv, tol, nullb = numerical_rank(M; rtol = rtol)
    v = verdict !== nothing ? verdict : (r >= target ? :full : :deficient)
    return RankAnalysis(quantity, method, target, r, sv, tol, v, labels,
                        _implicated(labels, nullb; wtol = wtol), nullb, detail)
end

"""
    scale_vector(model) -> Vector{Float64}

`state_scales(model)` as a vector ordered by `state_names(model)`.

One accessor because the interface returns a `Dict{Symbol,Float64}` on the
baked path and the analyses all need it positionally, aligned with the rows
of a Jacobian. Every analysis in `src/analysis/` goes through here, so
"which order are the scales in" is answered once. Refuses a model that
declares none rather than substituting an identity — the same refusal
`scaled_covariance` makes, for the same reason: an identity is not a
neutral default when the states span five orders of magnitude, it is a
specific and wrong claim about their relative sizes.
"""
function scale_vector(model::AbstractModel)
    s = state_scales(model)
    (s === nothing || isempty(s)) && throw(ArgumentError(
        "model $(nameof(typeof(model))) declares no `state_scales`, so this " *
        "analysis cannot be put in dimensionless coordinates and its singular " *
        "values would report the unit choices. Pass `scale = false` to accept " *
        "that, or give the model a `state_scales` method."))
    names = state_names(model)
    sv = if s isa AbstractDict
        for n in names
            haskey(s, n) || throw(ArgumentError(
                "state_scales for $(nameof(typeof(model))) has no entry for " *
                "state :$n; it covers $(sort(collect(keys(s))))"))
        end
        Float64[s[n] for n in names]
    else
        length(s) == length(names) || throw(DimensionMismatch(
            "state_scales has $(length(s)) entries for $(length(names)) states"))
        collect(Float64, s)
    end
    any(<=(0), sv) && throw(ArgumentError("state_scales must be positive, got $sv"))
    return sv
end

"""
    spectral_gap(r) -> Float64

Ratio of the smallest retained singular value to the largest discarded
one. How DEFENSIBLE the rank cut was: a gap of 1e12 means the tolerance
could have been anywhere over twelve orders of magnitude and the answer
would not move; a gap near 1 means the integer rank is an artefact of
where the tolerance was put and only the spectrum should be reported.

`Inf` when nothing was discarded, `0.0` when nothing was retained.
"""
function spectral_gap(r::RankAnalysis)
    sv = r.singular_values
    r.rank == 0 && return 0.0
    r.rank >= length(sv) && return Inf
    return sv[r.rank] / max(sv[r.rank + 1], eps())
end

function Base.show(io::IO, ::MIME"text/plain", r::RankAnalysis)
    key, desc = analysis_reference(r.method)
    println(io, "RankAnalysis: ", r.quantity, " via :", r.method)
    println(io, "  verdict     : ", r.verdict, "  (rank ", r.rank, " of ", r.target, ")")
    gap = spectral_gap(r)
    println(io, "  spectral gap: ", isfinite(gap) ? string(round(gap, sigdigits = 3)) : "Inf",
            gap < 10 && isfinite(gap) ? "   <- NARROW: the rank cut is tolerance-dependent" : "")
    if !isempty(r.singular_values)
        sv = r.singular_values
        shown = length(sv) <= 8 ? sv : vcat(sv[1:4], [NaN], sv[(end - 2):end])
        println(io, "  singular    : ",
                join((isnan(s) ? "..." : string(round(s, sigdigits = 3)) for s in shown), "  "))
    end
    isempty(r.deficient) || println(io, "  implicated  : ", r.deficient,
                                    "  (screen; see .null_basis for the directions)")
    for (k, v) in pairs(r.detail)
        println(io, "  ", rpad(String(k), 12), ": ", v)
    end
    print(io, "  origin      : \\cite{", key, "} — ", desc)
end

Base.show(io::IO, r::RankAnalysis) =
    print(io, "RankAnalysis(", r.quantity, ", :", r.method, ", ", r.verdict,
          ", rank ", r.rank, "/", r.target, ")")

# ── ANALYSIS GENERICS, IMPLEMENTED BY ext/IGCSymbolicExt.jl ──────────────
#
# DECISION 2026-08-21: reachability, observability and identifiability are
# excluded from the compiled package ENTIRELY -- not just the symbolic
# paths.
#
# The linear tests (:pbh, :kalman_rank, both Gramians) need only A and C
# and would compile fine. They are out anyway, because these models are
# genuinely NONLINEAR and a linear rank test returns an authoritative
# -looking answer about the LINEARISATION. Shipping that alone in a
# library for nonlinear models invites reading "rank 10, fully observable"
# as a property of the model -- a mistake made in this very repo, where a
# PBH result was reported as though it were a nonlinear certificate.
# Either both kinds are available or neither is.
#
# analysis_common.jl STAYS in the core: RankAnalysis, ANALYSIS_REFERENCES,
# numerical_rank and scale_vector are the shared vocabulary, and a type
# defined in an extension is not reachable as
# `InsulinGlucoseControl.RankAnalysis`.

"""    accessibility(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function accessibility end
"""    analyze(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function analyze end
"""    controllability_gramian(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function controllability_gramian end
"""    controllability_matrix(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function controllability_matrix end
"""    empirical_observability_gramian(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function empirical_observability_gramian end
"""    finite_horizon_gramian(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function finite_horizon_gramian end
"""    identifiable_parameter_names(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function identifiable_parameter_names end
"""    input_jacobian(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function input_jacobian end
"""    is_hurwitz(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function is_hurwitz end
"""    lie_bracket(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function lie_bracket end
"""    lie_derivatives(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function lie_derivatives end
"""    lie_observability(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function lie_observability end
"""    measurement_jacobian(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function measurement_jacobian end
"""    observability(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function observability end
"""    observability_gramian(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function observability_gramian end
"""    observability_matrix(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function observability_matrix end
"""    pbh_analysis(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function pbh_analysis end
"""    reachability(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function reachability end
"""    staircase_subspace(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function staircase_subspace end
"""    structural_identifiability(...) — analysis; ext/IGCSymbolicExt.jl, `using ModelingToolkit`."""
function structural_identifiability end

"""    symbolic_lie_observability(model, x; ...) — nonlinear observability
rank condition by exact symbolic differentiation. ext/IGCSymbolicExt.jl."""
function symbolic_lie_observability end

# ── DECLARED-BUT-UNIMPLEMENTED ANALYSES ──────────────────────────────────
#
# Moved here from identifiability.jl when the analysis modules became an
# extension. Empty marker types; no ModelingToolkit anywhere in them.

"""
    AbstractUnimplementedAnalysis

Supertype for analyses that are DECLARED, CITED, and deliberately not
implemented.

Same contract as `src/models/missing_models.jl` and
`src/control/missing_architectures.jl`: a named, constructible type whose
docstring carries the citation and the reason, and which refuses when
`analyze` is called on it. A gap recorded this way is greppable and
attributable; a gap left as an absence is invisible, and a reader cannot
tell "not implemented" from "not considered".
"""
abstract type AbstractUnimplementedAnalysis end

"""
    GlobalStructuralIdentifiability

DECLARED, NOT IMPLEMENTED. Decides GLOBAL structural identifiability by
differential elimination \\cite{ljungGladGlobal1994}; the reference
implementation is DAISY \\cite{belluDAISY2007}.

Why it is not here: the method needs Gröbner-basis elimination over the
differential ideal, whose cost is doubly exponential in the worst case and
which has no usable Julia implementation this package could call. The
LOCAL question — `structural_identifiability` — is decidable in polynomial
time and answers the practically important half: a locally unidentifiable
parameter is hopeless, full stop, and that is the case optimal experiment
design needs to be warned about.

What is lost: a parameter this package reports as locally identifiable may
still admit finitely many distinct global solutions.
"""
struct GlobalStructuralIdentifiability <: AbstractUnimplementedAnalysis end

"""
    TaylorSeriesIdentifiability

DECLARED, NOT IMPLEMENTED. Structural identifiability from the coefficients
of the power-series expansion of the output \\cite{pohjanpaloSystem1978}.

Why it is not here: it needs exact symbolic derivatives of the output at
`t = 0` to high order, which is the same symbolic blow-up that caps the
Lie path, without the numerical fallback the Lie path has.
"""
struct TaylorSeriesIdentifiability <: AbstractUnimplementedAnalysis end

"""
    ProbabilisticLocalObservability

DECLARED, NOT IMPLEMENTED. Sedoglavic's polynomial-time probabilistic test
for local algebraic observability \\cite{sedoglavicProbabilistic2002}.

Why it matters and why it is the right next thing to build: it evaluates
the rank at a RANDOM point over a finite field instead of symbolically,
which removes exactly the expression-swell that makes the exact path
unusable on a ten-state model — and unlike the numeric path here it has no
differencing error, so it can CERTIFY full rank on Hovorka. The verdict is
correct with probability bounded below rather than certainly, which for a
screening tool is the right trade.
"""
struct ProbabilisticLocalObservability <: AbstractUnimplementedAnalysis end

function _refuse(::T) where {T<:AbstractUnimplementedAnalysis}
    throw(ArgumentError(
        "$(nameof(T)) is declared but not implemented; see its docstring for " *
        "the citation and for what this package does instead."))
end

"""
    analyze(a::AbstractUnimplementedAnalysis, args...; kwargs...)

Refuses, naming the method and pointing at its docstring for the citation
and for what this package does instead.

Exists so a declared-but-unimplemented analysis is CALLABLE and fails
loudly, rather than being a type nobody can invoke. A stub that cannot be
called is indistinguishable from a stub that silently does nothing.
"""
analyze(a::AbstractUnimplementedAnalysis, args...; kwargs...) = _refuse(a)

# ── SYMBOLIC RECURSION BOUNDS ────────────────────────────────────────────
#
# Plain integers, and EXPORTED, so they belong in the core even though only
# the symbolic path consults them -- same reasoning as the CVGA grid
# boundaries. A caller deciding whether a nonlinear observability result is
# conclusive needs to know the order it was truncated at, and asking them
# to load ModelingToolkit to read an integer would be perverse.
#
# MAX_SYMBOLIC_EXPR_CHARS does NOT bound order-4+ expansion -- that is a
# recorded open problem, and the 6.4-hour runs it failed to prevent are why
# MAX_RELIABLE_LIE_ORDER exists at all.

"""
    MAX_RELIABLE_LIE_ORDER

Highest Lie-derivative order the symbolic observability path attempts. A
rank short of full at this order is INCONCLUSIVE, not a deficiency verdict:
the codistribution was truncated, not exhausted.
"""
const MAX_RELIABLE_LIE_ORDER = 3
"""
    MAX_SYMBOLIC_EXPR_CHARS

Expression-size ceiling that aborts symbolic recursion when it stops being
tractable. Does NOT bound order-4+ expansion -- a recorded open problem, and
the reason `MAX_RELIABLE_LIE_ORDER` exists.
"""
const MAX_SYMBOLIC_EXPR_CHARS = 200_000
