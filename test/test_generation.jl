# test/test_generation.jl — generation into scratch dir; compares against committed artifacts.

using Test
using InsulinGlucoseControl

const GEN_DIR = mktempdir()
const FRESH_ARTIFACTS = Dict{Symbol,String}()

const GEN_SCRIPT = joinpath(@__DIR__, "..", "gen", "generate.jl")

@testset "generation pipeline" begin
    bakeable_specs = filter(InsulinGlucoseControl.bakeable,
                            InsulinGlucoseControl.MODEL_REGISTRY)

    if isempty(bakeable_specs)
        @info "No bakeable models registered; nothing to generate."
    else
        # Load the generator's functions without running its main().
        gen_ok = try
            include(GEN_SCRIPT)
            true
        catch err
            @error """
            gen/generate.jl failed to LOAD. The generator itself is broken —
            this is a real failure, not a missing artifact. Common causes are
            Symbolics/MTK API drift (build_function keywords, getdefault).
            """ exception = (err, catch_backtrace())
            false
        end
        @test gen_ok

        if gen_ok
            for spec in bakeable_specs
                @testset "generate :$(spec.name)" begin
                    path = nothing
                    try
                        hash = source_hash(String.(spec.source_files))
                        # THE GENERATOR'S OWN ENTRY POINT, not a copy of its
                        # argument list. This hand-copied the kwargs and fell
                        # one behind when `insulin_units` was added, so the
                        # "staleness" it reported for :uva_padova was really
                        # this list disagreeing with the generator's.
                        path = emit_julia_for(spec, hash; out_dir = GEN_DIR)
                        FRESH_ARTIFACTS[spec.name] = path
                    catch err
                        @error "Generation failed for :$(spec.name)." exception = (err, catch_backtrace())
                    end
                    @test path !== nothing && isfile(path)

                    # If an artifact is committed, regenerating must be a
                    # no-op. This is the `go generate && git diff --exit-code`
                    # check, and it is what catches TOOLCHAIN drift — a source
                    # hash cannot, because the source is unchanged.
                    committed = joinpath(@__DIR__, "..", "src", "models", "baked",
                                         "$(spec.name)_baked.jl")
                    if path !== nothing && isfile(path) && isfile(committed)
                        strip_banner(f) = replace(read(f, String), r"^# =+.*?# =+\n\n"s => "")
                        same = strip_banner(committed) == strip_banner(path)
                        @test same
                        if !same
                            @error """
                            Committed artifact for :$(spec.name) is STALE — regenerating
                            produces different output with the source unchanged.
                            Either the source changed without regeneration, or a
                            dependency moved. Inspect, then:
                                julia --project=gen gen/generate.jl
                                julia --project=gen gen/snapshot_orderings.jl
                            """ committed
                        end
                    elseif path !== nothing && isfile(path)
                        @info """
                        :$(spec.name) generated successfully but nothing is committed yet.
                        The equivalence tests will run against the fresh artifact.
                        To commit it:  julia --project=gen gen/generate.jl
                        """ generated = path
                    end
                end
            end
        end
    end
end

@testset "P0.2: runtime does not use HovorkaModel.sys — baked is default" begin
    # Invariant: simulate and every estimator/controller call only
    # advance/observable_value/linearize_model — never HovorkaModel.sys.
    # HovorkaModel is gen-only input. Enforced by scanning src/ for
    # direct .sys access outside the model definition itself.
    src_root = joinpath(@__DIR__, "..", "src")
    offenders = String[]
    for (root, _, files) in walkdir(src_root)
        for file in files
            endswith(file, ".jl") || continue
            path = joinpath(root, file)
            # Allowlist: the model definition itself and the registry that
            # mentions HovorkaModel_sys as a registry entry.
            if occursin("src/models/hovorka.jl", path) ||
               occursin("src/models/model_registry.jl", path) ||
               occursin("src/models/baked", path)
                continue
            end
            txt = read(path, String)
            if occursin("HovorkaModel_sys", txt) || occursin("HovorkaModel(", txt)
                # HovorkaModel( should not appear in backbone/control/estimation
                if occursin("src/simulation", path) ||
                   occursin("src/control", path) ||
                   occursin("src/estimation", path)
                    push!(offenders, relpath(path, src_root) * ": HovorkaModel")
                end
            end
            if occursin(r"\.sys\b", txt) && !occursin("src/models", path)
                push!(offenders, relpath(path, src_root) * ": .sys")
            end
        end
    end
    @test isempty(offenders)
    if !isempty(offenders)
        @error "Runtime code references HovorkaModel/sys directly — baked is default" offenders
    end
    # Smoke must be baked-only: ensure test_smoke does not simulate on HovorkaModel
    smoke_txt = read(joinpath(@__DIR__, "test_smoke.jl"), String)
    # Allow exactly one live construct for parity check in testset 1
    live_count = length(collect(eachmatch(r"HovorkaModel\(PATIENT_PARAMS\)", smoke_txt)))
    @test live_count <= 1
    @test occursin("baked_hovorka", smoke_txt)
    @test occursin("baked_bergman", smoke_txt) || occursin("BakedModel", smoke_txt)
end
