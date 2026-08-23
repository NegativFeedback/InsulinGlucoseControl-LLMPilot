# test/test_api_reference.jl — checks docs/src/api_reference.md matches the
# method table. Regenerate: julia --project=. scripts/gen_api_reference.jl

using Test
using InsulinGlucoseControl

@testset "generated API reference is current" begin
    repo = dirname(@__DIR__)
    gen  = joinpath(repo, "scripts", "gen_api_reference.jl")
    ref  = joinpath(repo, "docs", "src", "api_reference.md")
    @test isfile(gen)
    @test isfile(ref)

    # Compare pre-call disk content vs regenerated text to detect drift.
    before = read(ref, String)
    m = Module(:APIRefGen)
    Core.eval(m, :(using InsulinGlucoseControl))
    Base.include(m, gen)
    # Use render(), not main() — main would heal the staleness being checked.
    after = Core.eval(m, :(render()))

    if after != before
        # DUMP THE DIFF rather than just asserting. "It is stale" without
        # saying how wasted a debugging cycle already: the cause was an
        # absolute path rendering differently between processes, invisible
        # from the assertion alone.
        write("/tmp/api_ref_generated.md", after)
        write("/tmp/api_ref_ondisk.md", before)
        @info "reference differs; wrote both for diffing" generated="/tmp/api_ref_generated.md" ondisk="/tmp/api_ref_ondisk.md"
    end
    @test after == before ||
          error("docs/src/api_reference.md is STALE — signatures changed " *
                "since it was generated. Run:\n" *
                "    julia --project=. scripts/gen_api_reference.jl")
end
