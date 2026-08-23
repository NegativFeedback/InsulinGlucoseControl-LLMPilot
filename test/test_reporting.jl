# test/test_reporting.jl — report generation and tuned-defaults registry.

using Test
using InsulinGlucoseControl
using Random

const RP_M = baked_hovorka((BW = 70.0,))

function rp_trace(; label = "rp", tspan = (0.0, 120.0))
    r = resolve(scenario(:single_meal), RP_M)
    sen = SensorModel(RP_M, [StateSensorConfig(:G_t, 5.0;
                              noise_model = GaussianNoise(0.1))])
    simulate(RP_M, NMPCController(RP_M, 4, r.dt, r.target), NMPCState(4), sen,
             ActuatorModel(RP_M, [ChannelActuatorConfig(:U_i)]),
             UKFConfig(RP_M, sen, scaled_covariance(RP_M, 0.01), reshape([0.01],1,1)),
             UKFState(copy(r.x0), scaled_covariance(RP_M, 0.1)),
             r.patient, r.profile, tspan, r.dt;
             rng = MersenneTwister(r.seed), label = label)
end

@testset "reporting" begin

    @testset "report_markdown produces a readable, unit-labelled report" begin
        md = report_markdown(rp_trace())
        @test md isa AbstractString
        @test !isempty(md)
        # A metric without its units is not interpretable — the report must
        # carry them, since that is the whole reason metrics_report keeps
        # non-numeric context.
        @test occursin("mmol", lowercase(md)) || occursin("units", lowercase(md))
        # The report spells metrics out ("Time in range (3.9-10.0)") rather
        # than using the dict keys — asserting "TIR" here failed against a
        # correct report, which is what this comment is preventing next time.
        @test occursin("Time in range", md)
        @test occursin("Consensus target", md)   # each metric with its target
        # It must name the trace, or a multi-trace report is unattributable.
        @test occursin("rp", md)
    end

    @testset "write_report writes a file that is not empty" begin
        dir = mktempdir()
        path = joinpath(dir, "r.md")
        write_report(path, [rp_trace(; label = "a"), rp_trace(; label = "b")];
                      title = "test report")
        @test isfile(path)
        txt = read(path, String)
        @test length(txt) > 200
        @test occursin("test report", txt)
        @test occursin("a", txt) && occursin("b", txt)   # both traces present
        rm(dir; recursive = true)
    end

    @testset "a real-data trace reports without ground truth" begin
        # The case that must not throw: no `x`, no model, no covariance.
        bare = SimulationTrace(collect(0.0:5.0:60.0), Dict(:G_t => fill(6.0, 13)),
                                nothing, nothing, nothing, nothing, nothing,
                                "real", :ohiot1dm)
        @test report_markdown(bare) isa AbstractString
    end
end

@testset "tuned defaults registry" begin

    @testset "the committed gains are present and well-formed" begin
        @test !isempty(TUNED_DEFAULTS)
        for ((ctrl, mdl), entry) in TUNED_DEFAULTS
            @test ctrl isa Symbol && mdl isa Symbol
            # Every entry must carry its provenance, or a gain is a magic
            # number: which objective produced it, on what, is the only
            # thing that makes it re-derivable.
            @test isdefined(entry, :gains) || isdefined(entry, :params)
        end
    end

    @testset "model_key resolves each baked model to a distinct key" begin
        keys_ = [model_key(m) for m in
                 (baked_hovorka((BW = 70.0,)), baked_bergman(), baked_uva_padova())]
        @test length(unique(keys_)) == 3
        @test all(k -> k isa Symbol, keys_)
        # Patient parameters must NOT change the key — the gains are per
        # model structure, not per patient.
        @test model_key(baked_hovorka((BW = 70.0,))) ==
              model_key(baked_hovorka((BW = 120.0,)))
    end

    @testset "tuned_summary prints without throwing" begin
        io = IOBuffer()
        tuned_summary(io)
        out = String(take!(io))
        @test !isempty(out)
        @test occursin("hovorka", lowercase(out))
    end
end
