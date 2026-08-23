# test/test_gri.jl — Glycemia Risk Index (klonoffGlycemia2022; weights unverified, structure only).

using Test
using InsulinGlucoseControl

gri_trace(g; model = baked_hovorka((BW = 70.0,))) =
    SimulationTrace(collect(0.0:5.0:5.0*(length(g)-1)), Dict(:G_t => collect(g)),
                     nothing, nothing, nothing, nothing, nothing, "gri", :simulated, model)

@testset "Glycemia Risk Index" begin

    @testset "zones partition the record exactly" begin
        # One sample per zone: percentages sum to 100, no gaps/overlaps.
        z = gri_zones(gri_trace([2.5, 3.5, 6.0, 12.0, 15.0]))
        @test z.very_low + z.low + z.in_range + z.high + z.very_high ≈ 100.0
        @test all(v -> 0.0 <= v <= 100.0, values(z))
        @test z.very_low ≈ 20.0 && z.in_range ≈ 20.0 && z.very_high ≈ 20.0
    end

    @testset "boundaries are half-open and do not double count" begin
        mgdl = baked_bergman()   # mg/dL model, so values are used directly
        # 54 is the very-low/low boundary; 70 low/in-range; 180 in/high;
        # 250 high/very-high. Each boundary value belongs to exactly one zone.
        for (v, field) in ((53.9, :very_low), (54.0, :low), (69.9, :low),
                           (70.0, :in_range), (180.0, :in_range),
                           (180.1, :high), (250.0, :high), (250.1, :very_high))
            z = gri_zones(gri_trace(fill(v, 4); model = mgdl))
            @test getfield(z, field) ≈ 100.0
        end
    end

    @testset "units are resolved from the model, not assumed" begin
        # 6.0 mmol/L == 108 mg/dL, in range. The same NUMBER read as mg/dL
        # would be severe hypoglycemia — this is the unit hazard that has
        # bitten this codebase twice.
        @test gri_zones(gri_trace(fill(6.0, 5))).in_range ≈ 100.0
        @test gri_zones(gri_trace(fill(6.0, 5); model = baked_bergman())).very_low ≈ 100.0
    end

    @testset "components separate, and the ordering the paper establishes holds" begin
        r = gri(gri_trace([2.5, 3.5, 6.0, 12.0, 15.0]))
        @test r.hypo_component > 0 && r.hyper_component > 0
        @test r.gri ≈ clamp(r.hypo_component + r.hyper_component, 0.0, 100.0)
        # The abstract states extreme zones outweigh moderate ones in BOTH
        # components. That ordering is verified; the magnitudes are not.
        @test GRI_W_VERY_LOW  > GRI_W_LOW
        @test GRI_W_VERY_HIGH > GRI_W_HIGH
        # Equal time in very-low vs low must therefore score hypo higher.
        @test gri(gri_trace([2.5, 2.5])).hypo_component >
              gri(gri_trace([3.5, 3.5])).hypo_component
        @test gri(gri_trace([15.0, 15.0])).hyper_component >
              gri(gri_trace([12.0, 12.0])).hyper_component
    end

    @testset "a perfect record scores zero; the index is bounded" begin
        @test gri(gri_trace(fill(6.0, 20))).gri == 0.0
        @test gri(gri_trace(fill(2.0, 20))).gri <= 100.0     # clamped
        @test gri(gri_trace(fill(2.0, 20))).gri > 0.0
    end

    @testset "EXCLUDED from metrics_report, deliberately" begin
        # The weights are unverified, so GRI must not reach a results table
        # merely by being present in a dict someone iterated.
        rep = metrics_report(gri_trace([2.5, 6.0, 15.0]); target = 6.0)
        @test !haskey(rep, :gri)
        @test !haskey(rep, :hypo_component)
        @test !(:gri in available_metrics(baked_hovorka((BW = 70.0,))))
    end

    @testset "empty input is refused" begin
        @test_throws ArgumentError gri_zones(gri_trace(Float64[]))
    end
end
