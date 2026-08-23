# test/test_mcmc.jl — Bayesian twinning (adaptive Metropolis).

using Test
using InsulinGlucoseControl
using LinearAlgebra, Random

const MC_M  = baked_hovorka((BW = 70.0,))
const MC_NM = state_names(MC_M)
const MC_X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                    :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[s] for s in MC_NM]

# Logged record from known model for parameter recovery.
function mc_dataset(; bw = 70.0, tf = 240.0, seed = 1)
    m = baked_hovorka((BW = bw,))
    s = SensorModel(m, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
    a = ActuatorModel(m, [ChannelActuatorConfig(:U_i)])
    c = NMPCController(m, 4, 5.0, 6.0)
    pat = Patient(:p, (BW = bw,), MC_X0, :synthetic)
    dp = STANDARD_SCENARIOS[:small_meal].profile
    tr = simulate(m, c, NMPCState(4), s, a, UKFConfig(m, s),
                  UKFState(copy(MC_X0), scaled_covariance(m, 0.1)), pat, dp,
                  (0.0, tf), 5.0; rng = MersenneTwister(seed))
    return logged_dataset(tr, pat, dp; seed = seed)
end

@testset "log-normal prior in log coordinates" begin
    spec = ParameterSpec(:BW, 70.0, 1.3, 40.0, 120.0)
    # Peaks at the median and is symmetric IN LOG SPACE, which is the whole
    # reason for sampling there.
    @test log_prior(spec, log(70.0)) > log_prior(spec, log(90.0))
    @test log_prior(spec, log(70.0)) > log_prior(spec, log(55.0))
    @test log_prior(spec, log(70.0 * 1.3)) ≈ log_prior(spec, log(70.0 / 1.3))
    # Bounds enter as a HARD PRIOR, not a rejection rule, so the posterior
    # is a well-defined density on the constrained region.
    @test log_prior(spec, log(500.0)) == -Inf
    @test log_prior(spec, log(1.0)) == -Inf
    # A gsd of 1 is a point mass and would make the prior degenerate.
    @test_throws ArgumentError log_prior(ParameterSpec(:x, 1.0, 1.0, 0.1, 10.0), 0.0)
end

@testset "MCMCTwinning construction" begin
    m = MCMCTwinning(; n_steps = 100, n_chains = 2)
    @test m.burn_in == 50                       # half, by default
    @test m.n_chains == 2
    # A SINGLE CHAIN CANNOT DIAGNOSE ITSELF — Gelman-Rubin is undefined for
    # one, and sampling without a convergence diagnostic produces numbers
    # that look like estimates.
    @test_throws ArgumentError MCMCTwinning(; n_chains = 1)
    @test_throws ArgumentError MCMCTwinning(; n_steps = 0)
    @test_throws ArgumentError MCMCTwinning(; n_steps = 10, burn_in = 10)
end

@testset "convergence diagnostics" begin
    # R̂ near 1 for chains from the same distribution, large for chains that
    # have not met.
    rng = MersenneTwister(1)
    same = [randn(rng, 500, 1) for _ in 1:3]
    apart = [randn(rng, 500, 1) .+ 10.0 * c for c in 1:3]
    @test all(gelman_rubin(same) .< 1.1)
    @test all(gelman_rubin(apart) .> 1.5)
    @test_throws ArgumentError gelman_rubin([randn(10, 1)])

    # ESS is ~n for independent draws and far smaller for a correlated
    # walk — which is the point: raw sample count is meaningless for MCMC.
    indep = randn(rng, 2000)
    walk = cumsum(randn(rng, 2000)) ./ 10
    @test effective_sample_size(indep) > 1000
    @test effective_sample_size(walk) < effective_sample_size(indep)
end

@testset "log-likelihood responds to the parameter" begin
    ds = mc_dataset()
    prob = SysIDProblem(ds, MC_M, [:BW];
        priors = Dict(:BW => ParameterSpec(:BW, 70.0, 1.3, 40.0, 120.0)),
        initial = Dict(:BW => 70.0))
    u = ds.u[:U_i]
    ll_true = log_likelihood(prob, Dict(:BW => 70.0); u = u, x0 = MC_X0)
    ll_far  = log_likelihood(prob, Dict(:BW => 115.0); u = u, x0 = MC_X0)
    @test isfinite(ll_true)
    # THE TRUTH MUST FIT BETTER THAN A DISTANT VALUE, or nothing downstream
    # can work. This is the assertion that the likelihood is wired to the
    # data at all.
    @test ll_true > ll_far

    # The Jacobian term is present: the log-posterior is not just
    # likelihood + prior.
    lp = log_posterior(prob, [log(70.0)]; u = u, x0 = MC_X0)
    bare = ll_true + log_prior(prob.priors[:BW], log(70.0))
    @test lp ≈ bare + log(70.0)
    # Out-of-bounds returns -Inf rather than a large finite number the
    # chain could wander into.
    @test log_posterior(prob, [log(500.0)]; u = u, x0 = MC_X0) == -Inf
end

@testset "recovers a known parameter" begin
    # THE CLAIM. A record generated at BW = 70 should identify near 70.
    ds = mc_dataset(; bw = 70.0)
    prob = SysIDProblem(ds, MC_M, [:BW];
        priors = Dict(:BW => ParameterSpec(:BW, 70.0, 1.4, 40.0, 120.0)),
        initial = Dict(:BW => 70.0))
    res = identify(prob, MCMCTwinning(; n_steps = 1500, n_chains = 3,
                                       rng = MersenneTwister(7));
                    u = ds.u[:U_i], x0 = MC_X0)

    @test res.method === :mcmc_adaptive_metropolis
    @test haskey(res.estimates, :BW)
    @test 55.0 < res.estimates[:BW] < 90.0      # within ~25% of truth
    @test res.diagnostics[:log_coordinates] === true
    @test res.diagnostics[:sampler] === :adaptive_metropolis
    @test length(res.diagnostics[:acceptance]) == 3
    @test all(0.0 .<= res.diagnostics[:acceptance] .<= 1.0)
    @test isfinite(res.diagnostics[:rhat][:BW])
    @test res.diagnostics[:ess][:BW] > 0

    # PROVENANCE TRACKS CONVERGENCE. An unconverged chain still returns
    # numbers; labelling them `:fitted` would let them flow downstream
    # indistinguishable from a good fit.
    @test res.provenance === (res.converged ? :fitted : :unconverged)
    # And convergence needs BOTH diagnostics — R̂ alone once declared a run
    # converged whose effective sample size was 8.3.
    if res.converged
        @test res.diagnostics[:rhat][:BW] < 1.1
        @test res.diagnostics[:ess][:BW] >= res.diagnostics[:ess_floor]
    end
    @info "MCMC twinning" bw=res.estimates[:BW] rhat=res.diagnostics[:rhat][:BW] ess=res.diagnostics[:ess][:BW]
end

@testset "refuses what it cannot sample" begin
    ds = mc_dataset()
    # A parameter with no prior: an improper prior on a physiological
    # quantity is not a defensible default.
    prob = SysIDProblem(ds, MC_M, [:BW]; priors = Dict{Symbol,ParameterSpec}())
    @test_throws ArgumentError identify(prob, MCMCTwinning(; n_steps = 20, n_chains = 2);
                                         u = ds.u[:U_i])
end

@testset "twin-and-replay pipeline" begin
    m = MC_M
    sf(mm) = SensorModel(mm, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
    af(mm) = ActuatorModel(mm, [ChannelActuatorConfig(:U_i)])
    ef(mm, ss) = (UKFConfig(mm, ss), UKFState(copy(MC_X0), scaled_covariance(mm, 0.1)))
    prof = STANDARD_SCENARIOS[:small_meal].profile

    @testset "synthetic patients carry the truth a DataFrame would lose" begin
        dss = synthetic_datasets(HovorkaWilinskaCohort(), 2,
                p -> baked_hovorka(p), mm -> NMPCController(mm, 4, 5.0, 6.0);
                sensor_fn = sf, actuator_fn = af, estimator_fn = ef,
                x0 = MC_X0, profile = prof, tspan = (0.0, 120.0), dt = 5.0,
                rng = MersenneTwister(3))
        @test length(dss) == 2
        @test all(d -> d isa LoggedDataset, dss)
        # THE REASON NOT TO ROUTE SYNTHETIC PATIENTS THROUGH A DATAFRAME:
        # these carry the true plant and true states, which is what makes a
        # synthetic case a VALIDATION case rather than just more data.
        @test all(d -> d.plant !== nothing, dss)
        @test all(d -> d.x !== nothing, dss)
        # Distinct patients, distinct records.
        @test dss[1].y[:G_t] != dss[2].y[:G_t]
        @test_throws ArgumentError synthetic_datasets(HovorkaWilinskaCohort(), 0,
                p -> baked_hovorka(p), mm -> NMPCController(mm, 4, 5.0, 6.0);
                sensor_fn = sf, actuator_fn = af, estimator_fn = ef,
                x0 = MC_X0, profile = prof)
    end

    @testset "a table reaches the same type, minus the truth" begin
        ds0 = mc_dataset(; tf = 120.0)
        tbl = (time = ds0.t, glucose = ds0.y[:G_t], insulin = ds0.u[:U_i])
        pat = Patient(:ext, NamedTuple(), MC_X0, :external)
        # `glucose_units` is REQUIRED here: an external table carries no
        # units metadata and guessing is the failure the units system
        # exists to prevent.
        ds = logged_dataset(tbl, pat, prof; glucose_units = :mmoll)
        @test ds isa LoggedDataset
        @test length(ds.t) == length(ds0.t)
        @test ds.plant === nothing      # external: the true plant is unknown
        @test ds.x === nothing
        @test_throws UndefKeywordError logged_dataset(tbl, pat, prof)
    end

    @testset "twin then replay, with provenance carried" begin
        ds = mc_dataset(; tf = 180.0)
        res = twin_and_replay(ds, m, [:BW],
                NMPCController(m, 4, 5.0, 5.5), sf(m), af(m);
                priors = Dict(:BW => ParameterSpec(:BW, 70.0, 1.4, 40.0, 120.0)),
                x0 = MC_X0,
                method = MCMCTwinning(; n_steps = 600, n_chains = 2,
                                       rng = MersenneTwister(5)),
                estimator = UKFConfig(m, sf(m)))
        @test res isa TwinReplayResult
        @test res.twin isa SysIDResult
        @test res.replay isa OPEResult
        @test res.twin_model isa AbstractModel
        # The twin model really carries the identified parameters.
        @test effective_patient_params(res.twin_model)[:BW] ≈ res.twin.estimates[:BW]
        @test res.validity in OPE_VALIDITY_TIERS
        @test res.twin_converged == res.twin.converged
        # An unconverged twin must NOT be reported as converged; the flag is
        # carried separately from the numbers precisely so it cannot be lost.
        res.twin_converged || @test any(w -> occursin("DID NOT CONVERGE", w), res.warnings)
        @info "twin-replay" bw=res.twin.estimates[:BW] validity=res.validity nwarn=length(res.warnings)
    end

    @testset "the logged insulin is the default, and zeros are refused" begin
        # Fitting a no-insulin model to a controlled record makes the
        # parameters absorb the missing input — measured at 118 kg against
        # a truth of 70. A dataset with no logged input says so rather than
        # quietly substituting zeros.
        ds = mc_dataset(; tf = 120.0)
        bare = LoggedDataset(ds.t, ds.y, Dict{Symbol,Vector{Float64}}(),
                              ds.patient, ds.profile, ds.behavior_label,
                              ds.provenance)
        @test_throws ArgumentError twin_and_replay(bare, m, [:BW],
                NMPCController(m, 4, 5.0, 6.0), sf(m), af(m);
                priors = Dict(:BW => ParameterSpec(:BW, 70.0, 1.4, 40.0, 120.0)),
                method = MCMCTwinning(; n_steps = 20, n_chains = 2),
                estimator = UKFConfig(m, sf(m)))
    end
end

@testset "the :twinned validity tier" begin
    # ORDER IS THE CONTRACT: code compares tiers by position, so a new tier
    # inserted in the wrong place silently reorders trustworthiness.
    @test OPE_VALIDITY_TIERS == (:paired_exact, :model_transfer, :twinned, :surrogate)
    @test tier_rank(:paired_exact) < tier_rank(:model_transfer) <
          tier_rank(:twinned) < tier_rank(:surrogate)
    # An unknown tier ranks worst rather than erroring, so a stale caller
    # degrades to caution instead of crashing.
    @test tier_rank(:not_a_tier) > tier_rank(:surrogate)

    # ONLY :surrogate IS PROMOTED. Promoting the stronger tiers would
    # INVERT the ordering while appearing to improve it: when the log came
    # from a simulator we hold, the true plant is available and a model
    # fitted to observations of it is a weaker claim, not a stronger one.
    @test InsulinGlucoseControl._twinned_tier(:surrogate) === :twinned
    @test InsulinGlucoseControl._twinned_tier(:model_transfer) === :model_transfer
    @test InsulinGlucoseControl._twinned_tier(:paired_exact) === :paired_exact

    # And it is earned, not automatic: an unconverged twin stays where it
    # was. Exercised with a deliberately starved chain.
    m = MC_M
    sf(mm) = SensorModel(mm, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
    af(mm) = ActuatorModel(mm, [ChannelActuatorConfig(:U_i)])
    ds = mc_dataset(; tf = 120.0)
    starved = twin_and_replay(ds, m, [:BW],
        NMPCController(m, 4, 5.0, 5.5), sf(m), af(m);
        priors = Dict(:BW => ParameterSpec(:BW, 70.0, 1.4, 40.0, 120.0)),
        x0 = MC_X0,
        method = MCMCTwinning(; n_steps = 30, n_chains = 2, adapt_after = 2,
                               rng = MersenneTwister(11)),
        estimator = UKFConfig(m, sf(m)))
    @test starved.validity in OPE_VALIDITY_TIERS
    if !starved.twin_converged
        @test starved.validity !== :twinned
        @test any(w -> occursin("DID NOT CONVERGE", w), starved.warnings)
    end
    @info "starved twin" converged=starved.twin_converged validity=starved.validity
end

@testset "an EXTERNAL record with a converged twin reaches :twinned" begin
    # THE PATH THE TIER EXISTS FOR, and one the tests above never take:
    # every dataset built by `mc_dataset` comes from `simulate`, so its base
    # tier is :model_transfer and the promotion never fires. A tier that is
    # never produced is a tier that was never tested.
    m = MC_M
    sf(mm) = SensorModel(mm, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
    af(mm) = ActuatorModel(mm, [ChannelActuatorConfig(:U_i)])

    # Strip a synthetic record down to what an external file would carry:
    # times, glucose, insulin — no plant, no true states.
    src = mc_dataset(; tf = 240.0)
    tbl = (time = src.t, glucose = src.y[:G_t], insulin = src.u[:U_i])
    ext = logged_dataset(tbl, Patient(:ext, NamedTuple(), MC_X0, :external),
                          src.profile; glucose_units = :mmoll)
    @test ext.plant === nothing
    @test ope_validity(ext, m) === :surrogate      # the base tier

    res = twin_and_replay(ext, m, [:BW],
            NMPCController(m, 4, 5.0, 5.5), sf(m), af(m);
            priors = Dict(:BW => ParameterSpec(:BW, 70.0, 1.4, 40.0, 120.0)),
            x0 = MC_X0,
            # A BUDGET THAT ACTUALLY CONVERGES. At 1200x2 this chain
            # returned BW = 98.9 unconverged, and the test passed anyway via
            # its else-branch — exercising nothing. A tier that is never
            # produced is a tier that was never tested, so the budget is
            # sized to produce it.
            #
            # The likelihood is not the problem: its surface on this record
            # peaks at exactly the true 70.0, and is byte-identical between
            # the synthetic and external routes. It is purely sampling cost.
            method = MCMCTwinning(; n_steps = 3000, n_chains = 3,
                                   rng = MersenneTwister(13)),
            estimator = UKFConfig(m, sf(m)))

    @test res.replay.validity === :surrogate       # the replay itself
    # THE PROMOTION IS ASSERTED, not branched around: with the budget above
    # this converges, and if it stops converging that is a regression worth
    # a red test rather than a silently-taken else-branch.
    @test res.twin_converged
    @test res.twin.identifiability.verdict === :identifiable
    @test res.validity === :twinned
    @test tier_rank(res.validity) < tier_rank(:surrogate)
    # And the twin found roughly the right patient.
    @test 55.0 < res.twin.estimates[:BW] < 90.0
    @info "external twin" converged=res.twin_converged bw=res.twin.estimates[:BW] validity=res.validity
end
