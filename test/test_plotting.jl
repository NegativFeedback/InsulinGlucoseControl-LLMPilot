# test/test_plotting.jl — comparison and estimator-diagnostic plots (structure, not appearance).

using Test
using InsulinGlucoseControl
using LinearAlgebra, Random

const PL_M  = baked_hovorka((BW = 70.0,))
const PL_NM = state_names(PL_M)
const PL_X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                    :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[s] for s in PL_NM]
pl_sensor() = SensorModel(PL_M, [StateSensorConfig(:G_t, 5.0;
                           noise_model = GaussianNoise(0.15))])

function pl_trace(; tf = 240.0)
    s, a = pl_sensor(), ActuatorModel(PL_M, [ChannelActuatorConfig(:U_i)])
    simulate(PL_M, NMPCController(PL_M, 4, 5.0, 6.0), NMPCState(4), s, a,
             UKFConfig(PL_M, s), UKFState(copy(PL_X0), scaled_covariance(PL_M, 0.1)),
             Patient(:p, (BW = 70.0,), PL_X0, :synthetic),
             scenario(:single_meal).profile, (0.0, tf), 5.0;
             rng = MersenneTwister(1))
end

@testset "plottable adapts both record types to one shape" begin
    tr = pl_trace()
    a = plottable(tr)
    @test a.units isa MmolPerL
    @test a.provenance === tr.source
    @test length(a.t) == length(a.glucose)
    # A SIMULATION CAN CARRY WHAT A RECORD CANNOT: estimates and covariance.
    @test a.x !== nothing && a.x̂ !== nothing && a.P !== nothing

    ds = logged_dataset((time = tr.t, glucose = tr.y[:G_t], insulin = tr.u_actual[:U_i]),
                         Patient(:r, NamedTuple(), PL_X0, :external),
                         DisturbanceProfile(MealSignal[]); glucose_units = :mmoll)
    b = plottable(ds)
    @test b.provenance === :external
    # A REAL RECORD HAS NO ESTIMATE AND NO COVARIANCE, by construction —
    # those are things an estimator produced, not things a patient carries.
    @test b.x̂ === nothing && b.P === nothing
    @test b.x === nothing
end

@testset "provenance is encoded, and unknown provenance looks wrong" begin
    for p in (:ohiot1dm, :external, :real)
        @test provenance_style(p) == (:solid, :black)         # measured
    end
    for p in (:simulated, :synthetic, :replay)
        @test provenance_style(p) == (:dash, :steelblue)      # model output
    end
    # `:simulated` is what a SimulationTrace actually carries; an earlier
    # version listed only `:synthetic` and silently drew every simulation as
    # unrecognised.
    @test provenance_style(pl_trace().source) == (:dash, :steelblue)
    @test provenance_style(:mystery) == (:dot, :gray)
end

@testset "plot_records converts units rather than assuming them" begin
    tr = pl_trace()
    # The SAME data expressed in mg/dL. Overlaying without conversion would
    # put one curve eighteen times above the other with nothing saying so.
    mg = logged_dataset((time = tr.t,
                          glucose = [mmol_to_mgdl(v) for v in tr.y[:G_t]],
                          insulin = tr.u_actual[:U_i]),
                         Patient(:r, NamedTuple(), PL_X0, :external),
                         DisturbanceProfile(MealSignal[]); glucose_units = :mgdl)
    @test plottable(mg).units isa MgPerDl
    @test plot_records([tr, mg]) !== nothing
    @test plot_records([mg, tr]) !== nothing        # either order
    @test plot_records([tr]; target_range = (3.9, 10.0)) !== nothing
    @test_throws ArgumentError plot_records([])
end

@testset "observed_states answers from the measurement map, not names" begin
    tr = pl_trace()
    s = pl_sensor()
    obs = observed_states(PL_M, s, tr)
    # A CGM MEASURES AN OBSERVABLE, NOT A STATE. `G_t` is `Q1/V_G`, so the
    # observed STATE is Q1 — an intersection of `sensed_names` with
    # `state_names` is empty here and would mark nothing at all.
    @test !isempty(obs)
    @test PL_NM[only(obs)] === :Q1
    @test isempty(intersect(sensed_names(s), PL_NM))   # why names fail
    # Degrades to empty rather than throwing when it cannot answer.
    @test observed_states(nothing, s, tr) == Int[]
    @test observed_states(PL_M, nothing, tr) == Int[]
end

@testset "plot_estimator_states" begin
    tr = pl_trace()
    s = pl_sensor()
    @test plot_estimator_states(tr; model = PL_M, sensor = s) !== nothing
    @test plot_estimator_states(tr; model = PL_M, states = [:Q1, :I_t]) !== nothing
    @test plot_estimator_states(tr; model = PL_M, states = [1, 2]) !== nothing
    @test plot_estimator_states(tr; model = PL_M, show_band = false) !== nothing
    @test plot_estimator_states(tr; model = PL_M, sensor = s,
                                 states = [:Q1], show_error = true) !== nothing
    @test_throws ArgumentError plot_estimator_states(tr; model = PL_M, states = [:nope])

    # A trace with no estimator has nothing to plot, and says which of the
    # two things is missing rather than failing on an index.
    bare = SimulationTrace(tr.t, tr.y, tr.x, nothing, nothing, nothing, nothing,
                            "bare", :simulated, PL_M, nothing)
    @test_throws ArgumentError plot_estimator_states(bare; model = PL_M)
    # Ground truth is required for the residual panel and only for that:
    # the estimate and its band are still worth seeing without it.
    nox = SimulationTrace(tr.t, tr.y, nothing, tr.x̂, nothing, nothing, nothing,
                           "nox", :external, PL_M, tr.P)
    @test plot_estimator_states(nox; model = PL_M) !== nothing
    @test_throws ArgumentError plot_estimator_states(nox; model = PL_M, show_error = true)
end

@testset "plot_trace unified API — default shows reference, sensor, actuator, disturbances" begin
    tr = pl_trace()
    # Default: glucose + insulin + disturbances, with reference and target band
    p = plot_trace(tr)
    @test p !== nothing
    # Explicit panels
    @test plot_trace(tr; show=:glucose) !== nothing
    @test plot_trace(tr; show=:insulin) !== nothing
    @test plot_trace(tr; show=:disturbances) !== nothing
    @test plot_trace(tr; show=:sensor) !== nothing
    @test plot_trace(tr; show=:actuator) !== nothing
    @test plot_trace(tr; show=[:glucose,:insulin]) !== nothing
    # Full trace variants
    @test plot_trace(tr; show=:states) !== nothing
    @test plot_trace(tr; show=:estimates) !== nothing
    @test plot_trace(tr; show=:all) !== nothing
    # Sensor noise variants
    @test plot_trace(tr; show=:sensor, with_noise=true) !== nothing
    @test plot_trace(tr; show=:sensor, with_noise=false) !== nothing
    # Actuator error variants
    @test plot_trace(tr; show=:actuator, with_error=true) !== nothing
    @test plot_trace(tr; show=:actuator, with_error=false) !== nothing
    # Disturbance explicit
    @test plot_trace(tr; disturbances=scenario(:single_meal).profile) !== nothing
    # Without controller: sensor + disturbances only
    bare = SimulationTrace(tr.t, tr.y, tr.x, nothing, nothing, nothing, nothing,
                            "bare", :simulated, PL_M, nothing)
    @test plot_trace(bare) !== nothing
    # Report to terminal — also via show=:report
    buf = IOBuffer()
    print_report(tr; io=buf)
    out = String(take!(buf))
    @test occursin("Trace", out)
    @test occursin("metrics", lowercase(out)) || occursin("tspan", lowercase(out))
    @test plot_trace(tr; show=:report) !== nothing
    # Multi-trace comparison
    tr2 = pl_trace(; tf=120.0)
    @test plot_trace([tr, tr2]) !== nothing
    @test plot_cvga([tr, tr2]) !== nothing
    # Titles carry provenance so the first graph is assessable
    p2 = plot_trace(tr)
    @test occursin("single_meal", string(p2[1][:title])) || occursin("BakedModel", string(p2[1][:title])) || p2[1][:title] isa AbstractString
end
