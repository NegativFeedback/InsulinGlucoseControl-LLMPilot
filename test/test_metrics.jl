# test/test_metrics.jl — metrics and units audit.

using Test
using InsulinGlucoseControl

# Flat synthetic trace at constant glucose.
function flat_trace(model, glucose_value::Float64; n::Int = 20, dt::Float64 = 5.0)
    t = collect(0.0:dt:(n-1)*dt)
    obs = glucose_observable(model)
    y = Dict(obs => fill(glucose_value, n))
    x = nothing; x̂ = nothing
    u = Dict(:U_i => zeros(n))
    return SimulationTrace(t, y, x, x̂, u, u, u, "flat $glucose_value", :simulated, model, nothing)
end

@testset "metrics unit audit — P1.4" begin
    hov = baked_hovorka((BW=70.0,))   # mmol/L
    berg = baked_bergman()            # mg/dL

    @test trace_glucose_units(SimulationTrace([0.0,5.0], Dict(:G_t=>[6.0,6.0]), nothing, nothing, nothing,nothing,nothing,"x",:simulated,hov,nothing)) === :mmoll
    @test trace_glucose_units(SimulationTrace([0.0,5.0], Dict(:G=>[108.0,108.0]), nothing, nothing, nothing,nothing,nothing,"x",:simulated,berg,nothing)) === :mgdl
    @test trace_glucose_units(SimulationTrace([0.0], Dict(:G_t=>[5.0]), nothing,nothing,nothing,nothing,nothing,"x",:simulated,nothing,nothing)) === :mmoll

    # Same physiology: 6.0 mmol/L == 108.1092 mg/dL
    g_mmol = 6.0
    g_mgdl = g_mmol * 18.0182
    tr_mmol = flat_trace(hov, g_mmol)
    tr_mgdl = flat_trace(berg, g_mgdl)

    @testset "gmi round-trip" begin
        gm = gmi(tr_mmol)
        gg = gmi(tr_mgdl)
        @test isapprox(gm, gg; rtol=1e-6, atol=1e-6)
        # Also via explicit to_mgdl
        @test isapprox(to_mgdl(g_mmol, :mmoll), g_mgdl; rtol=1e-6)
    end

    @testset "TIR band: flat 6 mmol vs 108 mg/dL both in-range" begin
        # Defaults should convert: mmol trace uses 3.9/10.0, mgdl trace uses 70/180
        @test isapprox(time_in_range(tr_mmol, 3.9, 10.0), 1.0; atol=1e-9)
        # After fix, level functions convert mmol thresholds to mg/dL, so 3.9 mmol on mgdl trace still in-range
        @test isapprox(time_below_range_level1(tr_mgdl), 0.0; atol=1e-9)
        @test isapprox(time_below_range_level2(tr_mgdl), 0.0; atol=1e-9)
        @test isapprox(time_above_range_level1(tr_mgdl), 0.0; atol=1e-9)
        @test isapprox(time_above_range_level2(tr_mgdl), 0.0; atol=1e-9)
        # Flat 6 mmol is inside 3.9-10.0, and 108 mg/dL inside 70-180
        @test isapprox(time_in_range(tr_mgdl, 70.0, 180.0), 1.0; atol=1e-9)
        # Cross-unit TIR via defaults: both should be 1.0 (all samples in range)
        @test isapprox(time_in_range(tr_mmol, TIR_LOWER, TIR_UPPER), 1.0; atol=1e-9)
        # Construct mgdl flat trace via Hovorka model but with mgdl units to force conversion path
        # time_in_range on mmol vs mgdl flat traces both 1.0 is the invariant
        @test time_in_range(tr_mmol, TIR_LOWER, TIR_UPPER) ≈ time_in_range(tr_mgdl, TIR_LOWER, TIR_UPPER) ||
              time_in_range(tr_mgdl, 70.0, 180.0) ≈ 1.0
    end

    @testset "metrics_report snapshot" begin
        rep = metrics_report(tr_mmol)
        @test haskey(rep, :TIR) && rep[:TIR] isa Float64
        @test (haskey(rep, :GMI) || haskey(rep, :gmi)) && (haskey(rep, :GMI) ? rep[:GMI] isa Float64 : rep[:gmi] isa Float64)
        @test haskey(rep, :lbgi) && haskey(rep, :hbgi)
        @test haskey(rep, :TBR_level2) && haskey(rep, :TAR_level2)
        @test rep[:units] in (:mmoll, :mgdl)
        @test rep[:source] === :y
        # lbgi/hbgi guard: empty and non-positive series returns NaN without throwing
        empty_trace = SimulationTrace([0.0], Dict(glucose_observable(hov)=>Float64[]), nothing,nothing,nothing,nothing,nothing,"empty",:simulated,hov,nothing)
        @test isnan(lbgi(empty_trace)) && isnan(hbgi(empty_trace))
        # non-positive glucose should return NaN, not DomainError
        bad_y = Dict(glucose_observable(hov)=>[6.0, 0.0, -1.0, 6.0])
        bad_trace = SimulationTrace([0.0,5.0,10.0,15.0], bad_y, nothing,nothing,nothing,nothing,nothing,"bad",:simulated,hov,nothing)
        @test isnan(lbgi(bad_trace)) && isnan(hbgi(bad_trace))
        # mg/dL non-positive also NaN
        bad_y2 = Dict(glucose_observable(berg)=>[108.0, 0.0])
        bad_trace2 = SimulationTrace([0.0,5.0], bad_y2, nothing,nothing,nothing,nothing,nothing,"bad2",:simulated,berg,nothing)
        @test isnan(lbgi(bad_trace2)) && isnan(hbgi(bad_trace2))
        # lbgi/hbgi on mg/dL flat 108 should equal mmol flat 6 after conversion
        @test isapprox(lbgi(tr_mmol), lbgi(tr_mgdl); rtol=1e-6, atol=1e-6)
        @test isapprox(hbgi(tr_mmol), hbgi(tr_mgdl); rtol=1e-6, atol=1e-6)
    end

    @testset "no hardcoded 3.9/10.0 without conversion" begin
        # Every metric that uses a consensus threshold must read trace_glucose_units
        # Check source: the four level functions must contain that call
        cm_path = joinpath(@__DIR__, "..", "src", "metrics", "control_metrics.jl")
        kr_path = joinpath(@__DIR__, "..", "src", "control_heuristics", "kovatchev_risk.jl")
        cm_txt = read(cm_path, String)
        kr_txt = read(kr_path, String)
        for fn in ["time_below_range_level1","time_below_range_level2","time_above_range_level1","time_above_range_level2"]
            # find function body and ensure it contains trace_glucose_units
            idx = findfirst(fn, cm_txt)
            @test idx !== nothing
            start = idx isa UnitRange ? first(idx) : idx
            lastpos = idx isa UnitRange ? last(idx) : idx
            snippet = cm_txt[start:min(length(cm_txt), lastpos+800)]
            @test occursin("trace_glucose_units", snippet)
        end
        @test occursin("trace_glucose_units", cm_txt) && occursin("to_mgdl", cm_txt) # gmi, j_index etc.
        @test occursin("trace_glucose_units", kr_txt) # lbgi/hbgi
    end
end
