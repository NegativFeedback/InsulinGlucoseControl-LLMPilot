# test/test_sysid.jl — system identification (stub: interface + identifiability only).

using Test
using InsulinGlucoseControl
using LinearAlgebra

const SID_M  = baked_hovorka((BW = 70.0,))
const SID_NM = state_names(SID_M)
const SID_X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                     :s1=>0.0,:s2=>0.0,:I_t=>5.0,:G1=>0.0,:G2=>0.0)[s] for s in SID_NM]

function sid_problem(params = [:S_IT, :ka1, :EGP0])
    pat  = Patient(:sid, (BW = 70.0,), SID_X0, :synthetic)
    prof = scenario(:single_meal).profile
    tbl  = (time = collect(0.0:5.0:120.0), glucose = fill(6.0, 25),
            insulin = fill(15.0, 25))
    ds   = logged_dataset(tbl, pat, prof; glucose_units = :mmoll)
    return SysIDProblem(ds, SID_M, params)
end

@testset "system identification (stub)" begin

    @testset "parameter_names dispatches instead of type-checking" begin
        @test !isempty(parameter_names(SID_M))
        @test :S_IT in parameter_names(SID_M)
        # Honest empty fallback for a type that exposes none, rather than
        # `model isa BakedModel ? model.params : Symbol[]` buried in a body.
        @test parameter_names(baked_bergman()) isa Vector{Symbol}
    end

    @testset "the problem refuses to be ill-posed" begin
        # "Fit everything" is the request the data cannot answer, so the
        # parameter set is required and explicit rather than defaulted.
        @test_throws ArgumentError sid_problem(Symbol[])
        @test_throws ArgumentError sid_problem([:not_a_parameter])
        @test_throws ArgumentError sid_problem([:S_IT, :S_IT])
        p = sid_problem()
        @test p.parameters == [:S_IT, :ka1, :EGP0]
        @test p.data.provenance === :external      # provenance survives
    end

    @testset "identifiability is computed, not asserted" begin
        r = identifiability(sid_problem(); u = [10.0], dt = 5.0)
        @test r isa IdentifiabilityReport
        @test r.parameters == [:S_IT, :ka1, :EGP0]
        @test size(r.fim) == (3, 3)
        @test issymmetric(Symmetric(r.fim))
        @test length(r.eigenvalues) == 3
        @test issorted(r.eigenvalues)
        @test r.verdict in (:identifiable, :partial, :unidentifiable)
        @test r.rank <= length(r.parameters)
        @test sort(vcat(r.identifiable, r.unidentifiable)) == sort(r.parameters)

        # THE PHYSICALLY MEANINGFUL ASSERTION. Over ONE 5-minute step,
        # insulin-action parameters cannot have influenced glucose yet —
        # Hovorka's insulin path runs s1 -> s2 -> I_t -> x1 -> glucose, which
        # takes hours. EGP0 enters the glucose derivative directly and acts
        # immediately. A tool that called S_IT identifiable here would be
        # broken, and a fit that returned a confident S_IT would be fiction.
        @test :EGP0 in r.identifiable
        @test :S_IT in r.unidentifiable
        @test r.verdict === :partial
        @test r.condition > 1e6          # effectively singular
    end

    @testset "identifiability is a property of the EXPERIMENT" begin
        # The same parameters over a longer horizon carry more information.
        # This is the premise of optimal experiment design, and it is why
        # the experiment is an argument rather than baked in.
        short = identifiability(sid_problem(); u = fill(10.0, 1),  dt = 5.0)
        long  = identifiability(sid_problem(); u = fill(10.0, 60), dt = 5.0)
        @test long.rank >= short.rank
        # More information about the insulin path specifically.
        i = findfirst(==(:S_IT), long.parameters)
        @test abs(long.fim[i, i]) >= abs(short.fim[i, i])
    end

    @testset "the measurement Jacobian carries the observable's scaling" begin
        # REGRESSION: `_default_H` first looked :G_t up in `state_names` and
        # wrote a 1 in that column. For Hovorka `G_t` is NOT a state — it is
        # an eliminated variable, Q1/(V_G*BW) — so the lookup returned
        # `nothing` and identifiability threw outright. Differentiating the
        # observable instead also picks up the ~0.006 scaling a selector row
        # would have silently replaced with 1.0, inflating the FIM by ~4
        # orders of magnitude.
        H = InsulinGlucoseControl._default_H(SID_M, SID_X0)
        @test size(H) == (1, length(SID_NM))
        q1 = findfirst(==(:Q1), SID_NM)
        @test H[1, q1] > 0
        @test H[1, q1] < 0.1                       # NOT 1.0
        # d(G_t)/d(Q1) = 1/(V_G * BW); V_G = 0.16 L/kg, BW = 70 kg.
        @test isapprox(H[1, q1], 1 / (0.16 * 70); rtol = 1e-4)
        # States off the glucose path contribute nothing.
        @test isapprox(H[1, findfirst(==(:s1), SID_NM)], 0.0; atol = 1e-8)
    end

end

# ─────────────────────────────────────────────────────────────────────────
# SINDy

"""Damped linear oscillator: dx/dt = -0.1x + 2y, dy/dt = -2x - 0.1y."""
function sindy_oscillator(; dt = 0.01, tmax = 20.0)
    A = [-0.1 2.0; -2.0 -0.1]
    t = collect(0.0:dt:tmax)
    X = Matrix{Float64}(undef, length(t), 2); X[1, :] = [2.0, 0.0]
    for i in 2:length(t)                      # RK4
        h = t[i] - t[i-1]; x = X[i-1, :]
        k1 = A*x; k2 = A*(x + h/2*k1); k3 = A*(x + h/2*k2); k4 = A*(x + h*k3)
        X[i, :] = x + h/6*(k1 + 2k2 + 2k3 + k4)
    end
    return t, X, A
end

@testset "SINDy" begin

    @testset "KNOWN ANSWER: recovers a linear oscillator exactly" begin
        # THE LOAD-BEARING TEST. If SINDy cannot recover a system whose
        # coefficients are known, nothing it reports about an unknown one
        # means anything.
        t, X, A = sindy_oscillator()
        r = sindy(t, X, [:x, :y], SINDy(; library = PolynomialLibrary(2),
                                         threshold = 0.05))
        @test r isa SINDyResult
        @test r.n_active == 4                       # exactly the true terms
        @test all(>(0.999), r.r2)
        ix = findfirst(==("x"), r.terms); iy = findfirst(==("y"), r.terms)
        @test isapprox(r.coefficients[ix, 1], A[1,1]; atol = 5e-3)
        @test isapprox(r.coefficients[iy, 1], A[1,2]; atol = 5e-3)
        @test isapprox(r.coefficients[ix, 2], A[2,1]; atol = 5e-3)
        @test isapprox(r.coefficients[iy, 2], A[2,2]; atol = 5e-3)
        # Every nonlinear term must be exactly zero, not merely small.
        for term in ("x^2", "x y", "y^2", "1")
            k = findfirst(==(term), r.terms)
            @test all(iszero, r.coefficients[k, :])
        end
        eqs = sindy_equations(r)
        @test length(eqs) == 2 && occursin("d(x)/dt", eqs[1])
        io = IOBuffer(); sindy_report(r; io = io)
        @test occursin("R2", String(take!(io)))
    end

    @testset "libraries enumerate and evaluate consistently" begin
        for lib in (PolynomialLibrary(1), PolynomialLibrary(2),
                    PolynomialLibrary(3; include_constant = false),
                    FourierLibrary(2))
            terms = library_terms(lib, [:a, :b])
            Θ = evaluate_library(lib, [1.0 2.0; 3.0 4.0])
            @test size(Θ, 2) == length(terms)     # names match columns
            @test size(Θ, 1) == 2
        end
        @test library_terms(PolynomialLibrary(2), [:x, :y]) ==
              ["1", "x", "y", "x^2", "x y", "y^2"]
        @test !("1" in library_terms(PolynomialLibrary(2; include_constant = false), [:x]))
        # CustomLibrary is how non-polynomial mechanism enters a discovery.
        cl = CustomLibrary([x -> x[1] / (1 + x[2])], ["x1/(1+x2)"])
        @test size(evaluate_library(cl, [2.0 1.0]), 2) == 1
        @test evaluate_library(cl, [2.0 1.0])[1] ≈ 1.0
        @test_throws DimensionMismatch CustomLibrary([sum], ["a", "b"])
        @test length(library_terms(CompositeLibrary(PolynomialLibrary(1), cl), [:x1, :x2])) ==
              length(library_terms(PolynomialLibrary(1), [:x1, :x2])) + 1
        @test_throws ArgumentError PolynomialLibrary(0)
    end

    @testset "derivative estimators, and the noisy-data failure point" begin
        t, X, A = sindy_oscillator()
        truth = reduce(vcat, [(A * X[i, :])' for i in 1:length(t)])
        efd = maximum(abs, estimate_derivatives(FiniteDifference(), t, X) .- truth)
        esg = maximum(abs, estimate_derivatives(SavitzkyGolay(), t, X) .- truth)
        @test efd < 1e-1
        @test esg < efd                # smoothing beats plain differencing
        # TV refuses rather than silently handing back finite differences —
        # which is precisely what a caller choosing TV is trying to avoid.
        @test_throws ArgumentError estimate_derivatives(TotalVariationDerivative(), t, X)
        @test_throws ArgumentError SavitzkyGolay(; window = 10)   # must be odd
        @test_throws ArgumentError SavitzkyGolay(; window = 3, order = 5)
    end

    @testset "stlsq is genuinely sparsifying" begin
        Θ = randn(200, 6); ξ = [3.0, 0.0, 0.0, -2.0, 0.0, 0.0]
        Ξ = stlsq(Θ, reshape(Θ * ξ, :, 1); threshold = 0.1)   # target is a MATRIX
        @test count(!iszero, Ξ) == 2
        @test isapprox(Ξ[1], 3.0; atol = 1e-8)
        @test isapprox(Ξ[4], -2.0; atol = 1e-8)
    end

    @testset "refuses data that has no full state" begin
        # SINDy needs every state. A CGM measures one of ten. Refusing is
        # the whole design, not a missing feature.
        x0 = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                   :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[s] for s in SID_NM]
        pat  = Patient(:s, (BW = 70.0,), x0, :synthetic)
        prof = scenario(:single_meal).profile
        tbl  = (time = collect(0.0:5.0:100.0), glucose = fill(6.0, 21),
                insulin = fill(15.0, 21))
        ds = logged_dataset(tbl, pat, prof; glucose_units = :mmoll)
        err = try; sindy(ds, SINDy()); nothing; catch e; e end
        @test err isa ArgumentError
        @test occursin("no true-state matrix", err.msg)
        @test occursin("hankel", lowercase(err.msg))   # names the honest route
        bare = SimulationTrace(collect(0.0:5.0:50.0),
                                Dict(:G_t => fill(6.0, 11)), nothing, nothing,
                                nothing, nothing, nothing, "bare", :ohiot1dm)
        @test_throws ArgumentError sindy(bare, SINDy())
    end

    @testset "hankel_embedding is the single-channel route" begin
        H = hankel_embedding(collect(1.0:10.0), 3)
        @test size(H) == (8, 3)
        @test H[1, :] == [1.0, 2.0, 3.0]
        @test H[8, :] == [8.0, 9.0, 10.0]
        @test size(hankel_embedding(collect(1.0:10.0), 3; stride = 2)) == (6, 3)
        @test_throws ArgumentError hankel_embedding(collect(1.0:3.0), 5)
        @test_throws ArgumentError hankel_embedding(collect(1.0:10.0), 0)
    end

    @testset "input validation" begin
        t, X, _ = sindy_oscillator()
        @test_throws DimensionMismatch sindy(t[1:10], X, [:x, :y], SINDy())
        @test_throws DimensionMismatch sindy(t, X, [:x], SINDy())
        @test_throws ArgumentError sindy(reverse(t), X, [:x, :y], SINDy())
    end
end

@testset "Ensemble SINDy" begin
    using Random

    @testset "inclusion probability separates real terms from noise-fitting" begin
        # THE POINT OF THE ENSEMBLE. A single fit reports coefficients and
        # R2, neither of which distinguishes "this term is in the dynamics"
        # from "this term absorbed some noise". Inclusion probability does.
        t, X, A = sindy_oscillator()
        Random.seed!(7)
        Xn = X .+ 0.002 .* randn(size(X))          # realistic measurement noise
        e = ensemble_sindy(t, Xn, [:x, :y],
                            SINDy(; derivative = SavitzkyGolay(), threshold = 0.05);
                            n_models = 40, subsample = 0.7, rng = MersenneTwister(1))
        @test e isa SINDyEnsembleResult
        @test size(e.inclusion) == (length(e.terms), 2)
        @test all(v -> 0.0 <= v <= 1.0, e.inclusion)
        ix = findfirst(==("x"), e.terms); iy = findfirst(==("y"), e.terms)
        # True terms appear in every fit.
        @test e.inclusion[ix, 1] == 1.0
        @test e.inclusion[iy, 1] == 1.0
        # Spurious terms do not. The separation is an order of magnitude,
        # which is far sharper than the coefficients themselves.
        for term in ("x^2", "x y", "y^2", "1")
            @test e.inclusion[findfirst(==(term), e.terms), 1] < 0.5
        end
        # Thresholding inclusion recovers exactly the true support.
        @test count(!iszero, stable_terms(e; min_inclusion = 0.8)) == 4
        @test isapprox(e.coefficients[ix, 1], A[1,1]; atol = 1e-2)
        @test isapprox(e.coefficients[iy, 1], A[1,2]; atol = 1e-2)
        io = IOBuffer(); ensemble_report(e; io = io)
        @test occursin("incl=", String(take!(io)))
    end

    @testset "spread is zero for a term found in only one fit" begin
        t, X, _ = sindy_oscillator()
        e = ensemble_sindy(t, X, [:x, :y], SINDy(; threshold = 0.05);
                            n_models = 5, rng = MersenneTwister(3))
        for i in eachindex(e.inclusion)
            iszero(e.inclusion[i]) && @test iszero(e.coefficients[i])
            iszero(e.inclusion[i]) && @test iszero(e.spread[i])
        end
        @test all(>=(0.0), e.spread)
    end

    @testset "reproducible under a fixed seed" begin
        t, X, _ = sindy_oscillator()
        m = SINDy(; threshold = 0.05)
        a = ensemble_sindy(t, X, [:x, :y], m; n_models = 8, rng = MersenneTwister(5))
        b = ensemble_sindy(t, X, [:x, :y], m; n_models = 8, rng = MersenneTwister(5))
        @test a.inclusion == b.inclusion
        @test a.coefficients == b.coefficients
    end

    @testset "input validation" begin
        t, X, _ = sindy_oscillator()
        m = SINDy(; threshold = 0.05)
        @test_throws ArgumentError ensemble_sindy(t, X, [:x, :y], m; n_models = 1)
        @test_throws ArgumentError ensemble_sindy(t, X, [:x, :y], m; subsample = 0.0)
        @test_throws ArgumentError ensemble_sindy(t, X, [:x, :y], m; subsample = 1.5)
        @test_throws DimensionMismatch ensemble_sindy(t[1:10], X, [:x, :y], m)
        # Same refusal as `sindy` for a source with no true state.
        bare = SimulationTrace(collect(0.0:5.0:50.0), Dict(:G_t => fill(6.0, 11)),
                                nothing, nothing, nothing, nothing, nothing,
                                "bare", :ohiot1dm)
        @test_throws ArgumentError ensemble_sindy(bare, m)
    end
end
