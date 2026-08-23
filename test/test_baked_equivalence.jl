# test/test_baked_equivalence.jl — HovorkaModel vs BakedModel numeric equivalence.
# Also guards against stale generated code.

using Test
using InsulinGlucoseControl
using OrdinaryDiffEq   # Tsit5 — used by SolverIntegrator, not re-exported
using LinearAlgebra

@testset "baked / symbolic equivalence" begin
    live = symbolic_model(:hovorka, (BW = 70.0,))

    # Prefer committed artifact; fall back to scratch dir from test_generation.jl.
    committed = joinpath(@__DIR__, "..", "src", "models", "baked", "hovorka_baked.jl")
    baked_path = isfile(committed) ? committed :
                 get(FRESH_ARTIFACTS, :hovorka, committed)
    if !isfile(baked_path)
        # Deliberately NOT `@test_skip`. That reports as "Broken", which in
        # Julia means "a test known to FAIL" — this test is not broken, the
        # generated artifact simply has not been produced yet. Reporting it
        # as Broken puts a permanent red-ish mark on a clean suite and
        # trains you to ignore the column. An @info states the actual
        # situation and the summary stays honest.
        @info """
        Skipping baked/symbolic equivalence: no generated artifact.
        Produce one with:  julia --project=gen gen/generate.jl
        """ baked_path
    else
        include(baked_path)

        baked = BakedModel(
            hovorka_f!, hovorka_J!, hovorka_Jp!,
            HOVORKA_OBSERVED,
            HOVORKA_STATES, HOVORKA_PARAMS,
            HOVORKA_CONTROL_INPUTS, HOVORKA_DISTURBANCE_INPUTS,
            HOVORKA_STATE_SCALES, HOVORKA_NONNEGATIVE_STATES,
            HOVORKA_SIMULATOR_CAPABLE, HOVORKA_DESIGN_CAPABLE, HOVORKA_GLUCOSE_UNITS,
            HOVORKA_INSULIN_UNITS,
            HOVORKA_MEAL_UNITS,
            (BW = 70.0,),
            HOVORKA_DEFAULTS,      # from the artifact itself — no MTK needed
            SolverIntegrator(Tsit5()),
            HOVORKA_SOURCE_HASH,
        )

        @testset "state ordering is identical" begin
            # HovorkaModel.advance carries a "VERIFY LOCALLY" caveat that
            # sol[end] matches post_simplify_states order. This is where
            # that assumption gets checked rather than assumed.
            @test state_names(live) == state_names(baked)
        end

        @testset "single step agrees" begin
            x0 = fill(1.0, length(state_names(live)))
            for (u, d) in ((0.0, 0.0), (0.02, 0.0), (0.02, 0.5))
                xl = advance(live,  x0, u, d, 0.0, 5.0)
                xb = advance(baked, x0, u, d, 0.0, 5.0)
                @test isapprox(xl, xb; rtol = 1e-6, atol = 1e-9)
            end
        end

        @testset "trajectory agrees over 4h" begin
            xl = fill(1.0, length(state_names(live)))
            xb = copy(xl)
            for k in 0:47
                t = 5.0 * k
                xl = advance(live,  xl, 0.02, 0.0, t, 5.0)
                xb = advance(baked, xb, 0.02, 0.0, t, 5.0)
            end
            @test isapprox(xl, xb; rtol = 1e-5, atol = 1e-8)
        end

        @testset "observables agree, including eliminated variables" begin
            # P0.1 expanded: parity per observable that BOTH paths can resolve.
            # observable_names(live) includes U_g (eliminated via U_g~G2/tmaxG) which
            # HovorkaModel.observable_value does not resolve — only G_t is
            # special-cased (see hovorka.jl:593). BakedModel can resolve U_g via
            # generated observed_fns, so looping over observable_names(live) throws
            # on live for U_g. Test the resolvable intersection: states + G_t.
            resolvable = vcat(state_names(live), [:G_t])
            x0 = fill(1.0, length(state_names(live)))
            for obs in resolvable
                @test isapprox(observable_value(live, obs, x0),
                               observable_value(baked, obs, x0); rtol = 1e-9, atol = 1e-9)
            end
            # Non-equilibrium point — nominal physiological state
            x_nom = collect(nominal_state(live))
            for obs in resolvable
                @test isapprox(observable_value(live, obs, x_nom),
                               observable_value(baked, obs, x_nom); rtol = 1e-9, atol = 1e-9)
            end
        end

        @testset "P0.2: advance parity over non-equilibrium grid (isapprox)" begin
            # Grid of (x,u,d) including non-equilibrium points, using isapprox not ==
            xs = [
                fill(1.0, length(state_names(live))),
                collect(nominal_state(live)),
                collect(nominal_state(live)) .+ 10.0,
                [n === :Q1 ? 200.0 : n === :I_t ? 20.0 : n === :G1 ? 50.0 : 1.0
                 for n in state_names(live)],
            ]
            ud_grid = [(0.0, 0.0), (0.02, 0.0), (0.05, 0.5), (0.0, 1.0), (0.1, 0.2)]
            for x0 in xs, (u, d) in ud_grid
                xl = advance(live,  x0, u, d, 0.0, 5.0)
                xb = advance(baked, x0, u, d, 0.0, 5.0)
                @test isapprox(xl, xb; rtol = 1e-6, atol = 1e-9)
            end
        end

        @testset "generated J! is the Jacobian of generated f!" begin
            # J! must be Jacobian of f! (same build_function pass).
            for x0 in (fill(1.0, length(state_names(baked))),
                       collect(nominal_state(baked)))
                n = length(state_names(baked))
                p  = param_vector(baked, 0.02, 0.0)
                A = linearize_model(baked, x0, 0.02, 0.0, 0.0)
                f = xx -> (du = similar(xx); baked.f!(du, xx, p, 0.0); du)
                A_fd = numerical_jacobian(f, x0; step = 1e-6)
                @test size(A) == (n, n)
                @test all(isfinite, A)
                @test isapprox(A, A_fd; rtol = 1e-5, atol = 1e-7)
            end
        end

        @testset "generated Jp! is the parameter Jacobian of generated f!" begin
            # Same argument for ∂f/∂θ, which is what oed_fim.jl will consume.
            # Untested until now, and a silently wrong Jp! would corrupt every
            # Fisher-information number downstream without any other symptom.
            for x0 in (fill(1.0, length(state_names(baked))),
                       collect(nominal_state(baked)))
                n  = length(state_names(baked))
                p  = param_vector(baked, 0.02, 0.0)
                Jp = parameter_jacobian(baked, x0, 0.02, 0.0, 0.0)
                g = pp -> (du = similar(x0); baked.f!(du, x0, pp, 0.0); du)
                Jp_fd = numerical_jacobian(g, p; step = 1e-6)
                @test size(Jp) == (n, length(baked.params))
                @test all(isfinite, Jp)
                @test isapprox(Jp, Jp_fd; rtol = 1e-4, atol = 1e-6)
            end
        end

        @testset ":expm approaches :fd as dt shrinks" begin
            # The property the old test was reaching for, stated so it is
            # actually true: freezing A is a good approximation only over an
            # interval short enough that the state barely moves. Asserting
            # CONVERGENCE rather than agreement-at-5-minutes is the honest
            # form, and it still catches a genuinely wrong continuous
            # Jacobian — which would not converge to the flow map at all.
            x0 = fill(1.0, length(state_names(baked)))
            errs = map((1.0, 0.1, 0.01)) do dt
                F_fd   = discrete_jacobian(baked, x0, 0.02, 0.0, 0.0, dt; method = :fd)
                F_expm = discrete_jacobian(baked, x0, 0.02, 0.0, 0.0, dt; method = :expm)
                maximum(abs.(F_fd .- F_expm))
            end
            @test errs[2] < errs[1]
            @test errs[3] < errs[2]
        end

        @testset "RK4 path tracks the solver path" begin
            rk = BakedModel(hovorka_f!, hovorka_J!, hovorka_Jp!, HOVORKA_OBSERVED,
                            HOVORKA_STATES, HOVORKA_PARAMS,
                            HOVORKA_CONTROL_INPUTS, HOVORKA_DISTURBANCE_INPUTS,
                            HOVORKA_STATE_SCALES, HOVORKA_NONNEGATIVE_STATES,
                            HOVORKA_SIMULATOR_CAPABLE, HOVORKA_DESIGN_CAPABLE, HOVORKA_GLUCOSE_UNITS,
                            HOVORKA_INSULIN_UNITS,
                            HOVORKA_MEAL_UNITS,
                            (BW = 70.0,),
                            HOVORKA_DEFAULTS, RK4Integrator(50),
                            HOVORKA_SOURCE_HASH)
            x0 = fill(1.0, length(state_names(baked)))
            @test isapprox(advance(rk, x0, 0.02, 0.0, 0.0, 5.0),
                           advance(baked, x0, 0.02, 0.0, 0.0, 5.0);
                           rtol = 1e-4, atol = 1e-6)
        end
    end
end
