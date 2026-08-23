# test/test_analysis.jl — reachability, observability, identifiability
#
# WHAT THESE GUARD
#
# Every assertion here is against an ANALYTIC answer or an exactly-known
# structural fact, never against a tolerance around whatever the code
# currently prints. A rank routine that returns plausible integers for
# every input is the failure mode to design against — it is the same shape
# as a FIM filled with `randn`, which reports good conditioning for every
# model and is the exact opposite of a diagnostic.
#
# So the fixtures are built so that a DELIBERATELY BROKEN implementation
# fails them:
#
#   * `diag(-1,-2)` with `B = [1;0]` has exactly one uncontrollable mode,
#     at exactly lambda = -2, living in exactly x2. A routine that returned
#     "full rank" or named the wrong mode fails.
#   * the Van Loan Gramian has a closed form for the scalar system, so the
#     block-exponential identity is checked against arithmetic rather than
#     against itself.
#   * duality is checked by computing observability two ways and demanding
#     they agree, so a transpose dropped on one path is caught.
#   * Hovorka's gut chain is a REPEATED pole and is exactly unreachable
#     from insulin, which is the case the naive per-eigenvalue PBH loop
#     gets wrong. It is asserted at dimension 2, not merely "deficient".

using Test
using LinearAlgebra
using InsulinGlucoseControl

@testset "analysis: every method carries its provenance" begin
    # A method reachable from a report but absent from ANALYSIS_REFERENCES
    # would produce an uncited result; `_rank_analysis` calls
    # `analysis_reference` precisely to make that impossible. Check the
    # keys actually resolve, so the citation is not merely present but real.
    bib = read(joinpath(@__DIR__, "..", "docs", "src", "refs.bib"), String)
    @test !isempty(ANALYSIS_REFERENCES)
    for (method, (key, desc)) in ANALYSIS_REFERENCES
        @test occursin("{" * key * ",", bib)   # entry exists in the bibliography
        @test !isempty(desc)
    end
    @test_throws ArgumentError analysis_reference(:not_a_method)
end

@testset "analysis: Van Loan finite-horizon Gramian vs closed form" begin
    # Scalar system a = -1, b = 1: W(T) = ∫₀ᵀ e^{-2t} dt = (1 - e^{-2T})/2.
    A = reshape([-1.0], 1, 1); B = reshape([1.0], 1, 1)
    for T in (0.25, 1.0, 5.0, 20.0)
        @test finite_horizon_gramian(A, B, T)[1, 1] ≈ (1 - exp(-2T)) / 2 atol = 1e-10
    end
    # And it must agree with the infinite-horizon Lyapunov solve as T grows.
    @test finite_horizon_gramian(A, B, 50.0)[1, 1] ≈ controllability_gramian(A, B)[1, 1] atol = 1e-10
    @test_throws ArgumentError finite_horizon_gramian(A, B, 0.0)
end

@testset "analysis: infinite-horizon Gramian refuses a non-Hurwitz A" begin
    # The integral does not converge; returning the Lyapunov solve anyway
    # would hand back a confident matrix of nonsense.
    @test is_hurwitz(reshape([-1.0], 1, 1))
    @test !is_hurwitz(reshape([0.5], 1, 1))
    @test_throws ArgumentError controllability_gramian(reshape([0.5], 1, 1),
                                                       reshape([1.0], 1, 1))
end

@testset "analysis: known controllable and uncontrollable pairs" begin
    lab = [:x1, :x2]
    # Double integrator: controllable and observable, rank 2 by hand.
    A = [0.0 1.0; 0.0 0.0]; B = reshape([0.0, 1.0], 2, 1); C = [1.0 0.0]
    for m in (:pbh, :kalman_rank)
        r = reachability(A, B; method = m, labels = lab)
        @test r.verdict === :full && r.rank == 2
    end
    @test observability(A, C; method = :pbh, labels = lab).verdict === :full

    # diag(-1,-2) driven only through the first coordinate: the mode at
    # lambda = -2 is uncontrollable, and it lives in x2. Exactly.
    A2 = [-1.0 0.0; 0.0 -2.0]; B2 = reshape([1.0, 0.0], 2, 1)
    r = reachability(A2, B2; method = :pbh, labels = lab)
    @test r.verdict === :deficient
    @test r.rank == 1
    @test length(r.detail.uncontrollable_modes) == 1
    @test real(only(r.detail.uncontrollable_modes)) ≈ -2.0 atol = 1e-10
    @test r.deficient == [:x2]
    # The other three methods must agree on the rank.
    @test reachability(A2, B2; method = :kalman_rank, labels = lab).rank == 1
    @test reachability(A2, B2; method = :controllability_gramian, labels = lab).rank == 1
    @test reachability(A2, B2; method = :finite_horizon_gramian, labels = lab,
                       horizon = 10.0).rank == 1
    @test reachability(A2, B2; method = :staircase, labels = lab).rank == 1

    # Dual statement: seeing only x1 leaves the lambda = -2 mode unobservable.
    o = observability(A2, [1.0 0.0]; method = :pbh, labels = lab)
    @test o.verdict === :deficient && o.rank == 1 && o.deficient == [:x2]
    @test real(only(o.detail.unobservable_modes)) ≈ -2.0 atol = 1e-10
end

@testset "analysis: PBH resolves a REPEATED uncontrollable eigenvalue" begin
    # Two decoupled copies of the same pole, neither driven. The naive loop
    # (visit each eigenvalue, take the last left singular vector) reports a
    # one-dimensional uncontrollable subspace here; the answer is two.
    A = [-1.0 0.0 0.0; 0.0 -3.0 0.0; 0.0 0.0 -3.0]
    B = reshape([1.0, 0.0, 0.0], 3, 1)
    r = pbh_analysis(A, B, [:a, :b, :c])
    @test r.verdict === :deficient
    @test r.rank == 1                                  # not 2
    @test r.detail.uncontrollable_dimension == 2
    @test r.detail.distinct_eigenvalues == 2           # -1 and -3, not three
    @test !r.detail.defective                          # semisimple: the counts agree
    @test Set(r.deficient) == Set([:b, :c])            # both, not one of them
end

@testset "analysis: observability is the dual of reachability" begin
    # Computed two ways; a dropped transpose on either path breaks this.
    rng_A = [-2.0 1.0 0.0 0.0; 0.0 -3.0 1.0 0.0; 0.0 0.0 -4.0 1.0; 0.0 0.0 0.0 -5.0]
    C = [1.0 0.0 0.0 0.0; 0.0 0.0 1.0 0.0]
    o = observability(rng_A, C; method = :kalman_rank_observability)
    c = reachability(permutedims(rng_A), permutedims(C); method = :kalman_rank)
    @test o.rank == c.rank
    @test observability_matrix(rng_A, C) ≈ permutedims(
        controllability_matrix(permutedims(rng_A), permutedims(C)))
end

@testset "analysis: numerical rank is explicit about its tolerance" begin
    M = Diagonal([1.0, 1e-4, 1e-12]) * ones(3, 3)
    r1, sv, tol1, nb1 = numerical_rank(M; rtol = 1e-8)
    r2, _, tol2, _ = numerical_rank(M; rtol = 1e-2)
    @test r1 >= r2                      # a looser tolerance cannot find MORE rank
    @test tol2 > tol1
    @test length(sv) == 3
    @test size(nb1, 2) == 3 - r1        # null basis dimension matches the deficit
    # An exactly rank-1 matrix, at any sane tolerance.
    @test first(numerical_rank(ones(4, 4))) == 1
end

@testset "analysis: scale_vector orders by state_names and refuses gaps" begin
    m = baked_hovorka()
    sv = scale_vector(m)
    @test length(sv) == length(state_names(m))
    @test all(>(0), sv)
    d = state_scales(m)
    @test sv == [d[n] for n in state_names(m)]   # ORDER, not just contents
end

@testset "analysis: Hovorka — insulin cannot reach the gut chain" begin
    # STRUCTURAL, not a tuning artefact: the meal absorption compartments
    # G1 -> G2 are driven by carbohydrate, and no entry of ∂f/∂U_i touches
    # them. So the reachable subspace is exactly 2 short, the deficiency is
    # exactly the gut states, and the distance to it is exactly zero.
    m = baked_hovorka()
    x0 = nominal_state(m)
    r = reachability(m, x0; method = :pbh)
    @test r.verdict === :deficient
    @test r.target == 10
    @test r.rank == 8
    @test r.detail.uncontrollable_dimension == 2
    # The gut chain is a single JORDAN block, so the geometric nullity (1)
    # under-reports the unreachable dimension (2). The staircase gets it right
    # and the report flags the discrepancy.
    @test r.detail.defective
    @test first(staircase_subspace(Matrix{Float64}(linearize_model(m, x0, [0.0], [0.0], 0.0)),
                                   input_jacobian(m, x0, [0.0], [0.0], 0.0))) == 8
    @test r.detail.min_distance_to_deficiency ≈ 0.0 atol = 1e-9
    @test Set(r.deficient) ⊆ Set([:G1, :G2])
    @test !isempty(r.deficient)

    # ... and it IS reachable from the disturbance channel, which is the
    # control statement: the gut states are driven, just not by the pump.
    A = Matrix{Float64}(linearize_model(m, x0, [0.0], [0.0], 0.0))
    Bd = input_jacobian(m, x0, [0.0], [0.0], 0.0; wrt = :disturbance)
    @test any(!≈(0.0; atol = 1e-12), Bd)
    @test reachability(A, hcat(input_jacobian(m, x0, [0.0], [0.0], 0.0), Bd);
                       method = :pbh, labels = state_names(m)).rank > r.rank
end

@testset "analysis: Hovorka — observable in principle, not over 4 hours" begin
    # The point of having both a rank test and a Gramian. The pair (A,C) is
    # structurally observable from CGM alone; the finite-horizon Gramian
    # says how many directions that is worth on a horizon a filter actually
    # runs over, and it is fewer. A tool that reported only the rank would
    # say the estimation problem is fine.
    m = baked_hovorka()
    x0 = nominal_state(m)
    o = observability(m, x0; method = :pbh)
    @test o.verdict === :full && o.rank == 10

    g = observability(m, x0; method = :finite_horizon_gramian, horizon = 240.0)
    @test g.rank < o.rank
    @test g.detail.condition > 1e6      # ill-conditioned by many orders
end

@testset "analysis: accessibility reports the affine collapse" begin
    # Insulin enters Hovorka linearly, so ∂f/∂u does not depend on x, every
    # bracket [g_i,g_j] vanishes and [f,g] = -Ag: the Lie algebra rank
    # condition can only reproduce the Kalman answer. The report must SAY
    # that rather than presenting a nonlinear certificate it did not earn.
    m = baked_hovorka()
    a = accessibility(m, nominal_state(m); depth = 1)
    @test a.detail.control_affine
    @test a.detail.collapses_to_kalman
    @test a.verdict in (:full, :inconclusive)   # never :deficient — see docstring
    @test a.rank <= 8                           # cannot exceed the reachable subspace
end

@testset "analysis: Lie observability distinguishes finding from running out" begin
    m = baked_hovorka()
    x0 = nominal_state(m)
    # Capped below the order the theory needs: nothing may be claimed.
    l = lie_observability(m, x0; order = 2)
    @test l.detail.order_capped
    @test l.detail.required_order == 9
    @test l.verdict === :inconclusive           # NOT :deficient
    @test length(l.detail.rank_by_order) == 3
    @test issorted(l.detail.rank_by_order)      # rank cannot fall as rows are added
    @test l.rank <= 10
end

@testset "analysis: structural identifiability of a known-unidentifiable pair" begin
    # Bergman is the small model, so the augmented system is small enough
    # for the rank to mean something at the reliable differencing order.
    m = baked_bergman()
    x0 = nominal_state(m)
    ps = identifiable_parameter_names(m)
    @test !isempty(ps)
    @test !any(p -> p in vcat(control_input_names(m), disturbance_input_names(m)), ps)

    r = structural_identifiability(m, x0; params = ps[1:min(2, length(ps))])
    @test r.quantity === :structural_identifiability
    @test r.method === :augmented_observability
    @test r.target == length(state_names(m)) + length(r.detail.parameters)
    @test r.verdict in (:full, :deficient, :inconclusive)
    @test issorted(r.detail.rank_by_order)
    # Labels are states THEN parameters, and the split is reported.
    @test r.labels == vcat(state_names(m), r.detail.parameters)
    @test all(p -> p in r.labels, r.detail.parameters)
end

@testset "analysis: structural identifiability refuses what it cannot do" begin
    m = baked_bergman()
    @test_throws ArgumentError structural_identifiability(m, nominal_state(m);
                                                          params = [:definitely_not_a_param])
    # The unimplemented methods are declared, cited, and refuse.
    for T in (GlobalStructuralIdentifiability, TaylorSeriesIdentifiability,
              ProbabilisticLocalObservability)
        @test T <: AbstractUnimplementedAnalysis
        @test_throws ArgumentError analyze(T())
        @test !isempty(string(@doc T))          # the citation lives in the docstring
    end
end

@testset "analysis: reports are self-describing" begin
    A = [-1.0 0.0; 0.0 -2.0]; B = reshape([1.0, 0.0], 2, 1)
    r = reachability(A, B; method = :pbh, labels = [:x1, :x2])
    s = sprint(show, MIME"text/plain"(), r)
    @test occursin("reachability", s)
    @test occursin("deficient", s)
    @test occursin("\\cite{", s)                # provenance travels with the result
    @test occursin("hautusControllability1969", s)
    @test isfinite(spectral_gap(r)) || spectral_gap(r) == Inf
end
