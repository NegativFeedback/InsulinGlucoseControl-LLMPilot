# test/test_composable_mhe.jl — composed horizon estimator (must reproduce MHEConfig; adds state constraints).

using Test
using InsulinGlucoseControl
using LinearAlgebra
using Random

const HE_M  = baked_hovorka((BW = 70.0,))
const HE_NM = state_names(HE_M)
const HE_X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                    :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[s] for s in HE_NM]

he_sensor() = SensorModel(HE_M, [StateSensorConfig(:G_t, 5.0;
                                  noise_model = GaussianNoise(0.1))])
he_QR() = (scaled_covariance(HE_M, 0.01), reshape([0.01], 1, 1))
he_pi() = scaled_covariance(HE_M, 0.1)

function he_run(est, est0; tspan = (0.0, 120.0))
    s = he_sensor()
    return simulate(HE_M, NMPCController(HE_M, 3, 5.0, 6.0), NMPCState(3), s,
                    ActuatorModel(HE_M, [ChannelActuatorConfig(:U_i)]),
                    est, est0, Patient(:he, (BW = 70.0,), HE_X0, :synthetic),
                    scenario(:single_meal).profile, tspan, 5.0;
                    rng = MersenneTwister(31), label = "he")
end

@testset "composable horizon estimation" begin

    @testset "EQUIVALENCE: composed == MHEConfig, exactly" begin
        Q, R = he_QR(); Π = he_pi(); s = he_sensor(); H = 4
        a = he_run(MHEConfig(HE_M, s, Q, R, H; arrival_weight = Π), MHEState(copy(HE_X0)))
        b = he_run(HorizonEstimator(HE_M, s, Q, R;
                                     window = FixedHorizon(H),
                                     arrival = FixedArrival(Π)),
                    HorizonEstimatorState(copy(HE_X0)))
        @test a.y[:G_t] == b.y[:G_t]
        @test a.x̂ == b.x̂            # the estimate itself, bit-for-bit
        @test a.x == b.x
    end

    @testset "window policies" begin
        @test FixedHorizon(5).n == 5
        @test_throws ArgumentError FixedHorizon(0)
        @test FullInformation(50).chunk == 50
        @test_throws ArgumentError FullInformation(0)
        # FullInformation keeps everything up to its chunk bound; a short
        # run therefore discards nothing.
        Q, R = he_QR(); s = he_sensor()
        e = HorizonEstimator(HE_M, s, Q, R; window = FullInformation(1000),
                              arrival = FixedArrival(he_pi()))
        tr = he_run(e, HorizonEstimatorState(copy(HE_X0)))
        @test all(isfinite, tr.x̂)
    end

    @testset "CONSTRAINTS: the capability MHEConfig does not have" begin
        # nonnegative_states is model metadata that already exists and is
        # already used by check_state_domain. MHE is the one estimator that
        # can enforce it, and did not.
        nn = nonnegative_states(HE_M)
        @test !isempty(nn)
        lo, hi = constraint_bounds(NonnegativeStates(), HE_M)
        @test length(lo) == length(HE_NM)
        for (i, sname) in pairs(HE_NM)
            @test lo[i] == (sname in nn ? 0.0 : -Inf)
        end
        @test all(isinf, hi)
        @test constraint_bounds(Unconstrained(), HE_M) === nothing

        bc = BoxConstraint(; lower = Dict(:Q1 => 1.0), upper = Dict(:Q1 => 500.0))
        blo, bhi = constraint_bounds(bc, HE_M)
        q1 = findfirst(==(:Q1), HE_NM)
        @test blo[q1] == 1.0 && bhi[q1] == 500.0
        @test blo[findfirst(!=(:Q1), HE_NM)] == -Inf
        @test_throws ArgumentError constraint_bounds(
            BoxConstraint(; lower = Dict(:not_a_state => 0.0)), HE_M)
        @test_throws ArgumentError constraint_bounds(
            BoxConstraint(; lower = Dict(:Q1 => 5.0), upper = Dict(:Q1 => 1.0)), HE_M)
    end

    @testset "a constrained run respects the bounds it declares" begin
        Q, R = he_QR(); s = he_sensor()
        e = HorizonEstimator(HE_M, s, Q, R; window = FixedHorizon(3),
                              arrival = FixedArrival(he_pi()),
                              constraint = NonnegativeStates())
        tr = he_run(e, HorizonEstimatorState(copy(HE_X0)))
        @test all(isfinite, tr.x̂)
        nn_idx = [i for (i, sn) in pairs(HE_NM) if sn in nonnegative_states(HE_M)]
        @test !isempty(nn_idx)
        # THE ASSERTION THAT MATTERS: no non-negative state is ever
        # estimated negative. An unconstrained estimator has no such
        # guarantee, and a downstream consumer given a negative glucose
        # mass is working with a physically unrealisable state.
        #
        # ONE assertion over the whole block, not one per (state, tick).
        # The looped form claimed ~258 of this suite's assertions for this
        # single property — 13% of the total count for one thing — and a
        # failure reported only the first offending sample. This form
        # reports the worst violation and its location, which is what you
        # actually need.
        worst = minimum(tr.x̂[nn_idx, :])
        @test worst >= -1e-8
        worst >= -1e-8 || @info "negative estimate" worst idx =
            argmin(tr.x̂[nn_idx, :])
    end

    @testset "arrival-cost strategies" begin
        Q, R = he_QR(); s = he_sensor(); Π = he_pi()
        @test arrival_weight(FixedArrival(Π), nothing) === Π
        # `EKFArrival` was a stub; it is now `FilteringArrival`, implementing
        # the filtering update of Rawlings/Mayne/Diehl §4.3 eq. 4.46. The
        # recursion itself is exercised in test_offset_free.jl; here we only
        # check the two strategies stay distinguishable.
        @test arrival_weight(FilteringArrival(Π), (arrival_cov = nothing,)) !==
              arrival_weight(FixedArrival(Π), nothing)
        # SmoothingArrival still refuses rather than silently behaving like
        # the filtering update, which would make any comparison vacuous —
        # and, worse, would break the arrival-cost underbound (RMD
        # Assumption 4.22) by double-counting the discarded measurements.
        err = try; arrival_weight(SmoothingArrival(Π), nothing); nothing; catch e; e end
        @test err isa ArgumentError
        @test occursin("declared stub", err.msg)
        @test occursin("FilteringArrival", err.msg)
    end

    @testset "construction validation" begin
        Q, R = he_QR(); s = he_sensor()
        @test_throws DimensionMismatch HorizonEstimator(HE_M, s, Q, R;
            arrival = FixedArrival(Matrix{Float64}(I, 3, 3)))
        # Design-capability is asserted, as for every other estimator.
        @test HorizonEstimator(HE_M, s, Q, R) isa AbstractEstimator
        @test belief_mean(HorizonEstimatorState(copy(HE_X0))) == HE_X0
    end
end
