# src/analysis/reachability.jl
#
# Can the input move the state, and how strongly in each direction.
#
# ── WHY THIS EXISTS FOR AN ARTIFICIAL PANCREAS ───────────────────────
#
# The plant has ONE actuated input (subcutaneous insulin) and ten states.
# Whether that one channel can reach the whole state space is not a
# rhetorical question — it decides what any controller can be asked to do,
# and a rank-deficient (A,B) means some direction of the physiology is
# beyond every controller in `src/control/`, not just the one being tuned.
# Before this file the package could linearize and could design LQR/MPC on
# the result, without ever asking whether the linearization was reachable.
#
# ── FOUR TESTS, BECAUSE THEY ANSWER DIFFERENT QUESTIONS ──────────────
#
# `:kalman_rank`  — the textbook condition \cite{kalmanGeneralTheory1960}.
#   Included for provenance and for small systems. It is the WORST
#   conditioned of the four: [B AB ... A^(n-1)B] raises A to the ninth
#   power on a ten-state model, and Paige \cite{paigeProperties1981} shows
#   the computed rank can be wrong for systems far smaller than Hovorka.
#   It is offered, and its own docstring says not to trust it here.
#
# `:pbh`  — Popov--Belevitch--Hautus \cite{hautusControllability1969,
#   popovHyperstability1964, belevitchClassical1968}. Tests each
#   eigenvalue separately, so a failure NAMES THE MODE: not "rank 9 of 10"
#   but "the mode at lambda = -0.0056 /min is not driven by insulin", and
#   its left eigenvector says which physiological states that mode lives
#   in. This is the one to read.
#
# `:controllability_gramian` — Moore \cite{moorePrincipalComponent1981}.
#   Rank is a yes/no about an idealisation; the Gramian is GRADED. A
#   direction that is reachable in principle but with a Gramian eigenvalue
#   1e-9 times the largest is not reachable with a pump that saturates.
#   For a system whose insulin authority is bounded and one-signed, the
#   graded answer is the honest one.
#
# `:finite_horizon_gramian` — Van Loan \cite{vanLoanComputingIntegrals1978}.
#   The infinite-horizon Gramian requires a Hurwitz A, which a
#   linearization about a non-equilibrium operating point need not be, and
#   "reachable eventually" is the wrong question for a controller with a
#   finite horizon anyway.
#
# ── NONLINEAR ────────────────────────────────────────────────────────
#
# `accessibility` implements the Lie algebra rank condition
# \cite{sussmannJurdjevicControllability1972}, resting on Chow--Rashevskii
# \cite{chowSysteme1939}. Note what it does NOT say: LARC gives
# ACCESSIBILITY (the reachable set has nonempty interior), which is weaker
# than controllability. For a system with a one-signed input — insulin can
# be delivered, never withdrawn — accessibility is genuinely the most that
# can be claimed, and reporting it as controllability would be a lie about
# the physiology.

"""
    input_jacobian(model, x, u, d, t; wrt = :control) -> Matrix

∂f/∂u (or ∂f/∂d with `wrt = :disturbance`) at an operating point, by
central differences on `continuous_rhs`.

Same recipe `build_linearization` already uses for its `B`, factored out
so reachability and that path cannot disagree about what B means. Central
differences rather than `ForwardDiff` for the reason given in
`sysid/system_identification.jl`: the baked path goes through a generated
closure whose dual-number tolerance is not guaranteed.
"""
function input_jacobian(model::AbstractModel, x::AbstractVector{<:Real},
                        u::AbstractVector{<:Real}, d::AbstractVector{<:Real},
                        t::Real; wrt::Symbol = :control)
    wrt in (:control, :disturbance) || throw(ArgumentError(
        "wrt must be :control or :disturbance, got :$wrt"))
    base = wrt === :control ? collect(float.(u)) : collect(float.(d))
    nx = length(state_names(model))
    nb = length(base)
    B = Matrix{Float64}(undef, nx, nb)
    for j in 1:nb
        h = max(1e-6, 1e-6 * max(abs(base[j]), 1.0))
        vp, vm = copy(base), copy(base)
        vp[j] += h; vm[j] -= h
        fp = wrt === :control ? continuous_rhs(model, x, vp, d, t) :
                                continuous_rhs(model, x, u, vp, t)
        fm = wrt === :control ? continuous_rhs(model, x, vm, d, t) :
                                continuous_rhs(model, x, u, vm, t)
        B[:, j] = (fp .- fm) ./ (2h)
    end
    return B
end

"""
    controllability_matrix(A, B) -> Matrix

`[B AB A²B ... A^(n-1)B]` \\cite{kalmanGeneralTheory1960}.

Built by repeated multiplication rather than by forming powers of `A`, but
that only softens the problem: this matrix is ill-conditioned by
construction and its numerical rank is not trustworthy beyond a handful of
states \\cite{paigeProperties1981}. Use `:pbh` or a Gramian on anything the
size of Hovorka. Provided because it is the definition.
"""
function controllability_matrix(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real})
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("A must be square, got $(size(A))"))
    size(B, 1) == n || throw(DimensionMismatch(
        "B has $(size(B,1)) rows but A is $n x $n"))
    blocks = Matrix{Float64}[Matrix{Float64}(B)]
    for _ in 2:n
        push!(blocks, Matrix{Float64}(A) * blocks[end])
    end
    return reduce(hcat, blocks)
end

"""
    observability_matrix(A, C) -> Matrix

`[C; CA; ...; CA^(n-1)]` \\cite{kalmanContributions1960}. Here rather than in
`observability.jl` because it is literally `controllability_matrix(A', C')'`
— the duality is the point, and writing it twice would let the two drift.
"""
observability_matrix(A::AbstractMatrix{<:Real}, C::AbstractMatrix{<:Real}) =
    permutedims(controllability_matrix(permutedims(A), permutedims(C)))

"""
    is_hurwitz(A; margin = 0.0) -> Bool

Whether every eigenvalue has real part below `-margin`. Gate for the
infinite-horizon Gramian, which does not exist otherwise.
"""
is_hurwitz(A::AbstractMatrix{<:Real}; margin::Real = 0.0) =
    maximum(real, LinearAlgebra.eigvals(Matrix{Float64}(A))) < -Float64(margin)

"""
    controllability_gramian(A, B) -> Matrix

Infinite-horizon `W_c` from `A W + W A' + B B' = 0`
\\cite{moorePrincipalComponent1981}. Requires `A` Hurwitz; refuses
otherwise, naming the offending eigenvalue and pointing at
`finite_horizon_gramian` rather than returning the garbage the Lyapunov
solve would produce.
"""
function controllability_gramian(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real})
    Am = Matrix{Float64}(A); Bm = Matrix{Float64}(B)
    if !is_hurwitz(Am)
        λ = argmax(real, LinearAlgebra.eigvals(Am))
        throw(ArgumentError(
            "the infinite-horizon controllability Gramian requires a Hurwitz A; " *
            "this A has an eigenvalue at $λ (real part >= 0), so the integral " *
            "does not converge. Use `finite_horizon_gramian(A, B, T)`, which is " *
            "defined for any A \\cite{vanLoanComputingIntegrals1978}."))
    end
    return LinearAlgebra.lyap(Am, Bm * permutedims(Bm))
end

"""
    observability_gramian(A, C) -> Matrix

Infinite-horizon `W_o` from `A'W + WA + C'C = 0`. The dual of
`controllability_gramian` \\cite{moorePrincipalComponent1981}.
"""
observability_gramian(A::AbstractMatrix{<:Real}, C::AbstractMatrix{<:Real}) =
    controllability_gramian(permutedims(A), permutedims(C))

"""
    finite_horizon_gramian(A, B, T) -> Matrix

`W_c(T) = ∫₀ᵀ e^{Aτ} B B' e^{A'τ} dτ`, by the block-matrix-exponential
identity of Van Loan \\cite{vanLoanComputingIntegrals1978}:

    M = [ -A   BB' ;  0   A' ] ,   exp(M T) = [ F11 F12 ; 0 F22 ]
    W(T) = F22' * F12

One `exp` of a `2n x 2n` matrix, no quadrature, and — the reason it is here
— no Hurwitz requirement. A linearization about a glucose operating point
that is not an equilibrium has no infinite-horizon Gramian at all, and a
controller with a 3-hour horizon was never asking about `T = ∞`.
"""
function finite_horizon_gramian(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real},
                                T::Real)
    T > 0 || throw(ArgumentError("horizon T must be positive, got $T"))
    Am = Matrix{Float64}(A); Bm = Matrix{Float64}(B)
    n = size(Am, 1)
    M = zeros(Float64, 2n, 2n)
    M[1:n, 1:n]         = -Am
    M[1:n, (n+1):2n]    = Bm * permutedims(Bm)
    M[(n+1):2n, (n+1):2n] = permutedims(Am)
    F = exp(M .* Float64(T))
    F12 = F[1:n, (n+1):2n]
    F22 = F[(n+1):2n, (n+1):2n]
    W = permutedims(F22) * F12
    return (W .+ permutedims(W)) ./ 2      # symmetrize; the identity is exact, floats are not
end

"""
    staircase_subspace(A, B; rtol) -> (dim, Q)

Dimension and an orthonormal basis of the REACHABLE SUBSPACE
`span{B, AB, A²B, …}`, by orthogonal deflation
\\cite{paigeProperties1981, golubMatrix2013}.

Builds the Krylov space one block at a time, orthogonalising against
everything already found and taking the numerical rank of the new block
from its SVD, instead of forming `[B AB … A^(n-1)B]` and ranking that. Same
subspace, but every intermediate quantity stays orthonormal, so the
condition number does not compound with each power of `A` — which is the
whole objection Paige raises to the textbook matrix.

WHY THE RANK CANNOT COME FROM PBH INSTEAD. PBH correctly identifies WHICH
eigenvalues are uncontrollable, but the dimension of the unreachable
subspace is NOT the sum of the geometric nullities of `[A-λI B]` when an
eigenvalue is defective. Hovorka is exactly that case: the gut absorption
chain `G1 -> G2` is a single Jordan block, so `A - λI` there has a
one-dimensional left null space while the unreachable subspace is
two-dimensional. Subtracting nullities reports rank 9; the truth is 8.
"""
function staircase_subspace(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real};
                            rtol::Real = 1e-8)
    Am = Matrix{Float64}(A); Bm = Matrix{Float64}(B)
    n = size(Am, 1)
    tol = Float64(rtol) * max(LinearAlgebra.opnorm(Am, 2),
                              LinearAlgebra.opnorm(Bm, 2), eps())
    Q = zeros(Float64, n, 0)
    block = Bm
    while size(Q, 2) < n
        size(Q, 2) > 0 && (block = block .- Q * (permutedims(Q) * block))
        isempty(block) && break
        F = LinearAlgebra.svd(block; full = false)
        k = count(>(tol), F.S)
        k == 0 && break
        Qnew = F.U[:, 1:k]
        Q = hcat(Q, Qnew)
        block = Am * Qnew
    end
    return (size(Q, 2), Q)
end

"""
    pbh_analysis(A, B, labels; rtol, quantity) -> RankAnalysis

Popov--Belevitch--Hautus \\cite{hautusControllability1969}: `(A,B)` is
controllable iff `rank[A - λI  B] = n` at every eigenvalue `λ` of `A`.

Reads better than a single rank because it is PER MODE. `rank` counts
controllable modes, `singular_values` holds `σ_min([A-λI B])` for each
DISTINCT eigenvalue — the distance to uncontrollability of that mode,
which is the graded version — and every left null vector of a failing mode
goes into `null_basis`, so `deficient` names the states the uncontrollable
subspace actually lives in.

REPEATED EIGENVALUES ARE CLUSTERED FIRST, and the whole null space of a
failing `[A-λI B]` is taken, not one vector of it. Iterating over
`eigvals` directly and taking the last left singular vector each time —
the obvious implementation — visits a double eigenvalue twice and returns
the SAME vector both times, so a two-dimensional uncontrollable subspace
is reported as one-dimensional. That is not hypothetical here: Hovorka's
gut absorption chain `G1 -> G2` is a repeated pole, and it is exactly the
subspace insulin cannot reach, so the one case this test exists to catch
is the case the naive form gets wrong.
"""
function pbh_analysis(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real},
                      labels::Vector{Symbol}; rtol::Real = 1e-8,
                      quantity::Symbol = :reachability)
    Am = Matrix{Float64}(A); Bm = Matrix{Float64}(B)
    n = size(Am, 1)
    scale = max(LinearAlgebra.opnorm(Am, 2), LinearAlgebra.opnorm(Bm, 2), eps())
    tol = Float64(rtol) * scale

    # Cluster eigenvalues that agree to within the same relative tolerance, so
    # a repeated pole is tested once and its full null space is taken.
    λall = LinearAlgebra.eigvals(Am)
    λtol = Float64(rtol) * max(maximum(abs, λall; init = 0.0), eps()) * 1e3
    λuniq = ComplexF64[]
    for λ in λall
        any(μ -> abs(μ - λ) <= λtol, λuniq) || push!(λuniq, ComplexF64(λ))
    end

    σmins = Float64[]; bad = ComplexF64[]; wvecs = Vector{Vector{Float64}}()
    n_uncontrollable = 0
    for λ in λuniq
        M = hcat(Am .- λ .* Matrix{ComplexF64}(LinearAlgebra.I, n, n), Bm)
        F = LinearAlgebra.svd(M; full = true)
        s = F.S
        push!(σmins, isempty(s) ? 0.0 : minimum(s))
        # Rows of [A-λI B] number n, so the left null space has dimension
        # n - rank. Every one of its vectors is a left eigenvector w with
        # w'A = λw' and w'B = 0 — an uncontrollable mode.
        nullity = n - count(>(tol), s)
        if nullity > 0
            push!(bad, λ)
            n_uncontrollable += nullity
            for k in 0:(nullity - 1)
                w = real.(F.U[:, n - k])
                push!(wvecs, w ./ max(LinearAlgebra.norm(w), eps()))
            end
        end
    end

    nullb = isempty(wvecs) ? zeros(Float64, n, 0) : reduce(hcat, wvecs)
    # The RANK is the dimension of the reachable subspace, from the staircase.
    # It is NOT `n - sum(geometric nullities)`: those differ whenever an
    # uncontrollable eigenvalue is defective. See `staircase_subspace`.
    reach_dim, _ = staircase_subspace(Am, Bm; rtol = rtol)
    return RankAnalysis(quantity, :pbh, n, reach_dim, sort(σmins; rev = true), tol,
                        n_uncontrollable == 0 ? :full : :deficient,
                        labels, _implicated(labels, nullb), nullb,
                        (uncontrollable_modes = bad,
                         distinct_eigenvalues = length(λuniq),
                         uncontrollable_dimension = n - reach_dim,
                         defective = n - reach_dim != n_uncontrollable,
                         min_distance_to_deficiency = isempty(σmins) ? 0.0 : minimum(σmins)))
end

"""
    reachability(A, B; method, labels, rtol, horizon) -> RankAnalysis
    reachability(model, x; u, d, t, method, rtol, horizon, scale) -> RankAnalysis

Can the input move the state.

`method` is one of `:pbh` (default, and the one to read), `:kalman_rank`,
`:controllability_gramian`, `:finite_horizon_gramian`. See this file's
header for what each answers and why they are not interchangeable.

The model form linearizes at `(x, u, d, t)` first, so the answer is about
THAT OPERATING POINT — reachability of a nonlinear system is a local
property and a single verdict for the whole state space would be a
category error. For the global question see `accessibility`.

`scale = true` (default) divides each state row by `state_scales(model)`
before the rank is taken. Without it the SVD of a Hovorka matrix reports
the rank of its unit choices: `Q1` is ~1e2 and `x1` ~1e-3, so an unscaled
spectrum spans five orders of magnitude before any dynamics are involved.
"""
function reachability(A::AbstractMatrix{<:Real}, B::AbstractMatrix{<:Real};
                      method::Symbol = :pbh,
                      labels::Union{Nothing,Vector{Symbol}} = nothing,
                      rtol::Real = 1e-8, horizon::Real = 0.0)
    n = size(A, 1)
    lab = labels === nothing ? [Symbol("x", i) for i in 1:n] : labels
    length(lab) == n || throw(DimensionMismatch(
        "$(length(lab)) labels for an $n-state system"))

    if method === :pbh
        return pbh_analysis(A, B, lab; rtol = rtol)
    elseif method === :staircase
        dim, Q = staircase_subspace(A, B; rtol = rtol)
        # Null basis: the orthogonal complement of the reachable subspace.
        comp = dim < n ? LinearAlgebra.nullspace(permutedims(Q)) : zeros(Float64, n, 0)
        return RankAnalysis(:reachability, :staircase, n, dim,
                            LinearAlgebra.svdvals(controllability_matrix(A, B)),
                            Float64(rtol), dim >= n ? :full : :deficient, lab,
                            _implicated(lab, comp), comp,
                            (unreachable_dimension = n - dim,))
    elseif method === :kalman_rank
        return _rank_analysis(:reachability, :kalman_rank,
                              permutedims(controllability_matrix(A, B)), lab;
                              target = n, rtol = rtol,
                              detail = (caveat = "ill-conditioned by construction; prefer :pbh \\cite{paigeProperties1981}",))
    elseif method === :controllability_gramian
        W = controllability_gramian(A, B)
        return _rank_analysis(:reachability, :controllability_gramian, W, lab;
                              target = n, rtol = rtol,
                              detail = (horizon = Inf,
                                        condition = _cond(W)))
    elseif method === :finite_horizon_gramian
        horizon > 0 || throw(ArgumentError(
            "method :finite_horizon_gramian needs `horizon` > 0 (minutes); got $horizon"))
        W = finite_horizon_gramian(A, B, horizon)
        return _rank_analysis(:reachability, :finite_horizon_gramian, W, lab;
                              target = n, rtol = rtol,
                              detail = (horizon = Float64(horizon),
                                        condition = _cond(W)))
    end
    throw(ArgumentError("unknown method :$method; expected one of " *
        ":pbh, :kalman_rank, :controllability_gramian, :finite_horizon_gramian"))
end

function reachability(model::AbstractModel, x::AbstractVector{<:Real};
                      u::AbstractVector{<:Real} = zeros(length(control_input_names(model))),
                      d::AbstractVector{<:Real} = zeros(length(disturbance_input_names(model))),
                      t::Real = 0.0, method::Symbol = :pbh, rtol::Real = 1e-8,
                      horizon::Real = 0.0, scale::Bool = true)
    A = Matrix{Float64}(linearize_model(model, x, u, d, t))
    B = input_jacobian(model, x, u, d, t)
    A, B = scale ? _scale_state_coords(model, A, B) : (A, B)
    r = reachability(A, B; method = method, labels = state_names(model),
                     rtol = rtol, horizon = horizon)
    return r
end

"""
    _scale_state_coords(model, A, B) -> (Ã, B̃)

Similarity transform into units of `state_scales`: with `S = diag(scales)`,
`Ã = S⁻¹ A S` and `B̃ = S⁻¹ B`. Rank is invariant under it — that is the
point, it is a change of coordinates, not a change of system — but the
SINGULAR VALUES are not, and they are what the tolerance cuts. Refuses a
model with no declared scales rather than substituting an identity, for
the same reason `scaled_covariance` does.
"""
function _scale_state_coords(model::AbstractModel, A::Matrix{Float64}, B::Matrix{Float64})
    sv = scale_vector(model)
    return (Diagonal(1 ./ sv) * A * Diagonal(sv), Diagonal(1 ./ sv) * B)
end

_cond(W::AbstractMatrix{<:Real}) =
    (s = LinearAlgebra.svdvals(Matrix{Float64}(W)); isempty(s) ? Inf :
     maximum(s) / max(minimum(s), eps()))

# ── nonlinear: the Lie algebra rank condition ────────────────────────

"""
    lie_bracket(F, G, x; step) -> Vector{Float64}

`[F,G](x) = (∂G/∂x) F(x) − (∂F/∂x) G(x)`, by central differences.

Numeric rather than symbolic because the fields here come out of a
generated `f!` and a finite-difference input Jacobian, neither of which
has a symbolic form to bracket. The cost is accuracy: each nesting level
of central differencing loses roughly half the remaining digits, which is
why `accessibility` caps its depth and says so in the report rather than
quietly returning a rank computed from noise.
"""
function lie_bracket(F, G, x::AbstractVector{<:Real}; step::Float64 = 1e-6)
    xv = collect(float.(x))
    dG = numerical_jacobian(G, xv; step = step)
    dF = numerical_jacobian(F, xv; step = step)
    return dG * F(xv) .- dF * G(xv)
end

"""
    accessibility(model, x; u, d, t, depth, rtol, scale, step) -> RankAnalysis

Lie algebra rank condition \\cite{sussmannJurdjevicControllability1972},
resting on Chow--Rashevskii \\cite{chowSysteme1939}.

Builds the accessibility distribution from the drift `f` and the input
fields `g_j = ∂f/∂u_j`, adding iterated brackets `[f,·]` and `[g_j,·]` up
to `depth`, and reports the rank of the resulting span at `x`.

THREE THINGS THIS DOES NOT CLAIM, each of which matters here:

  * **Accessibility, not controllability.** A full-rank distribution means
    the reachable set has nonempty interior. With insulin — an input that
    can be delivered but never withdrawn — that is the strongest true
    statement available, and calling it controllability would misdescribe
    the physiology.
  * **Local, at `x`.** Same as the linear form; the distribution is
    evaluated at one point.
  * **Bounded by the arithmetic.** Nested central differences degrade with
    `depth`. When the depth cap is reached without full rank the verdict is
    `:inconclusive`, never `:deficient` — the computation ran out of
    accuracy, which is not evidence of a deficiency.

When every `g_j` turns out to be state-independent (`detail.control_affine`)
the system is affine in the input at this point, `[g_i,g_j] = 0` and
`[f,g] = −(∂f/∂x)g`, so the distribution collapses to
`span{g, Ag, A²g, …}` — exactly the Kalman reachable subspace of the
linearization. That is reported rather than hidden, because it means the
nonlinear test has added nothing at this point and the linear answer is
the whole answer.
"""
function accessibility(model::AbstractModel, x::AbstractVector{<:Real};
                       u::AbstractVector{<:Real} = zeros(length(control_input_names(model))),
                       d::AbstractVector{<:Real} = zeros(length(disturbance_input_names(model))),
                       t::Real = 0.0, depth::Int = 2, rtol::Real = 1e-8,
                       scale::Bool = true, step::Float64 = 1e-6)
    depth >= 0 || throw(ArgumentError("depth must be >= 0, got $depth"))
    xv = collect(float.(x))
    nx = length(state_names(model))
    nu = length(control_input_names(model))
    nu > 0 || throw(ArgumentError(
        "model $(nameof(typeof(model))) declares no control inputs, so it has " *
        "no accessibility distribution to compute"))

    f = z -> continuous_rhs(model, z, u, d, t)
    gs = [z -> input_jacobian(model, z, u, d, t)[:, j] for j in 1:nu]

    # Is g state-dependent at all? If not, the algebra collapses (see docstring).
    affine = all(LinearAlgebra.opnorm(numerical_jacobian(g, xv; step = step), 2) <=
                 1e-8 * max(LinearAlgebra.norm(g(xv)), 1.0) for g in gs)

    fields = Vector{Vector{Float64}}([g(xv) for g in gs])
    closures = Vector{Any}(collect(gs))
    for _ in 1:depth
        new_closures = Any[]
        for G in closures
            for F in vcat(Any[f], collect(gs))
                push!(new_closures, let F = F, G = G
                    z -> lie_bracket(F, G, z; step = step)
                end)
            end
        end
        isempty(new_closures) && break
        for H in new_closures
            push!(fields, H(xv))
        end
        closures = new_closures
    end

    M = reduce(hcat, fields)                    # nx x (number of fields)
    scale && (M = Diagonal(1 ./ scale_vector(model)) * M)

    r, sv, tol, nullb = numerical_rank(permutedims(M); rtol = rtol)
    verdict = r >= nx ? :full : :inconclusive   # never :deficient — see docstring
    return RankAnalysis(:reachability, :lie_algebra_rank, nx, r, sv, tol, verdict,
                        state_names(model), _implicated(state_names(model), nullb),
                        nullb,
                        (depth = depth, n_fields = length(fields),
                         control_affine = affine,
                         collapses_to_kalman = affine,
                         note = affine ?
                            "g is state-independent here: the distribution equals the Kalman reachable subspace of the linearization" :
                            "g is state-dependent: the nonlinear test carries information the linearization does not",
                         accuracy_caveat = "nested central differences; verdict is :inconclusive rather than :deficient when short of full rank"))
end
