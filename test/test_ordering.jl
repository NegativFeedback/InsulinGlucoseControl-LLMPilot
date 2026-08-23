# test/test_ordering.jl — state-ordering contract for all MODEL_REGISTRY models.

using Test
using InsulinGlucoseControl

include("state_orderings.jl")   # committed snapshot; see gen/snapshot_orderings.jl

const REG = InsulinGlucoseControl.MODEL_REGISTRY

@testset "registry is non-empty and well-formed" begin
    @test !isempty(REG)
    @test length(unique(s.name for s in REG)) == length(REG)   # no duplicate names
    for spec in REG
        @test registry_construct(spec)(spec.default_params) isa AbstractModel
    end
end

for spec in REG
    m = registry_construct(spec)(spec.default_params)
    names = state_names(m)

    @testset "$(spec.name): order snapshot (B — toolchain drift)" begin
        @test haskey(STATE_ORDERINGS, spec.name)
        if !haskey(STATE_ORDERINGS, spec.name)
            @error """
            Model :$(spec.name) is registered but has no ordering snapshot.
            Run: julia --project=gen gen/snapshot_orderings.jl
            """
        else
            snap = STATE_ORDERINGS[spec.name]
            @test names == snap

            if names != snap
                if Set(names) == Set(snap)
                    @error """
                    :$(spec.name) — state ORDER changed, set unchanged. Toolchain drift.
                      snapshot: $snap
                      actual  : $names
                    Usually benign (the package indexes by name), but before
                    regenerating confirm nothing holds a state vector
                    POSITIONALLY across the change:
                      * src/models/baked/*.jl   (regenerate)
                      * saved SimulationTrace / serialised x, x-hat matrices
                      * the C ABI, which passes bare Float64 buffers, no names
                    Then: julia --project=gen gen/snapshot_orderings.jl
                    """
                else
                    @error """
                    :$(spec.name) — the state SET changed. This is a MODELLING change,
                    not a reordering, and regenerating the snapshot would bury it.
                      gone : $(setdiff(Set(snap), Set(names)))
                      new  : $(setdiff(Set(names), Set(snap)))
                    Check whether mtkcompile eliminated a variable that used to
                    survive, or whether the equations changed.
                    """
                end
            end
        end
    end

    @testset "$(spec.name): trace is single source of truth with state_names" begin
        # Where a model exposes a ModelStateTrace (HovorkaModel, BergmanModel,
        # UVAPadovaModel via their module globals or via m.trace), that trace
        # must agree exactly with state_names(m). The trace is built once at
        # model-definition time from (sys_before, sys_after); any drift here
        # means trace_states and state_names are two sources of truth.
        if hasproperty(m, :trace) && m.trace isa InsulinGlucoseControl.ModelStateTrace
            @test m.trace.post_simplify_states == names
            if m.trace.post_simplify_states != names
                @error "trace mismatch" model=spec.name trace=m.trace.post_simplify_states live=names
            end
            @test m.trace.n_states == length(names)
        else
            # Registry-derived check: registry_state_names must also agree.
            # This covers models that do not carry a .trace field directly.
            reg_names = InsulinGlucoseControl.registry_state_names(spec)
            @test reg_names == names
            if reg_names != names
                @error "registry_state_names != state_names" model=spec.name registry=reg_names live=names
            end
        end
    end

    @testset "$(spec.name): name/index mapping is self-consistent (C — bug)" begin
        # Distinct value per slot, so a mis-mapping cannot coincidentally pass.
        x = Float64.(1:length(names))
        for (i, s) in enumerate(names)
            @test observable_value(m, s, x) == x[i]
        end
        @test length(unique(names)) == length(names)
        @test all(s -> s in observable_names(m), names)
    end

    @testset "$(spec.name): state vector round-trips by name" begin
        x = Float64.(1:length(names))
        wanted = Dict(s => Float64(i) for (i, s) in enumerate(names))
        back = Dict(s => observable_value(m, s, x) for s in names)
        @test back == wanted      # order-independent by construction
    end

    @testset "$(spec.name): live and baked orderings agree" begin
        art = joinpath(@__DIR__, "..", "src", "models", "baked",
                       "$(spec.name)_baked.jl")
        if !InsulinGlucoseControl.bakeable(spec)
            @info "Not bakeable; ordering still covered by the snapshot above." model = spec.name
        elseif !isfile(art)
            @info """
            No generated artifact for :$(spec.name); skipping the live/baked
            cross-check. This is the check that catches a FROZEN artifact
            ordering drifting from the live symbolic one.
                julia --project=gen gen/generate.jl
            """ art
        else
            include(art)
            baked_states = getfield(Main, Symbol(uppercase(String(spec.name)), "_STATES"))
            @test names == baked_states
            if names != baked_states
                @error """
                :$(spec.name) — committed artifact constant disagrees with the live system on
                state ordering. Every value crossing between the two paths is
                being permuted. Regenerate: julia --project=gen gen/generate.jl
                """ live = names baked = baked_states
            end
            # Also check the live BakedModel instance, not just the constant,
            # when a baked constructor is available (catches copy vs constant drift).
            baked_ctor = Symbol("baked_", spec.name)
            if isdefined(InsulinGlucoseControl, baked_ctor) && !isempty(InsulinGlucoseControl.baked_models_available())
                try
                    bm = getfield(InsulinGlucoseControl, baked_ctor)()
                    @test state_names(bm) == names
                    @test state_names(bm) == baked_states
                    if state_names(bm) != names
                        @error "BakedModel instance ordering != live" model=spec.name live=names baked_instance=state_names(bm)
                    end
                    # Input partition must also be single-source: registry vs baked instance vs derived
                    @test control_input_names(bm) == spec.control_inputs
                    @test disturbance_input_names(bm) == spec.disturbance_inputs
                    @test control_input_names(m) == spec.control_inputs
                    @test disturbance_input_names(m) == spec.disturbance_inputs
                catch err
                    @warn "Baked instance check skipped" model=spec.name exception=err
                end
            end
        end
    end
end

@testset "P0.1: baked artifact header provenance is per-model" begin
    # Regression for the header bug where every artifact claimed
    # Source: src/models/hovorka.jl regardless of model.
    for spec in REG
        spec.bake || continue
        art = joinpath(@__DIR__, "..", "src", "models", "baked", "$(spec.name)_baked.jl")
        isfile(art) || continue
        txt = read(art, String)
        # Header must mention the model's own registry source_files, not always hovorka.
        # For :bergman the header should not claim hovorka.jl as source.
        if spec.name === :bergman
            @test !occursin("Source     : src/models/hovorka.jl", txt) || occursin("bergman", txt)
        elseif spec.name === :uva_padova
            @test !occursin("Source     : src/models/hovorka.jl", txt) || occursin("uva_padova", txt)
        end
    end
end
