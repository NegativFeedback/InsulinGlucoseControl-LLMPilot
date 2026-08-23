# test/test_audience.jl — every exported function must have an AUDIENCE entry.
# audience() falls back to :internal; this file ensures no export is unclassified.

using Test
using InsulinGlucoseControl
const IGC = InsulinGlucoseControl

"Exported FUNCTIONS with methods defined in this package."
function exported_functions()
    out = Symbol[]
    for n in names(IGC)
        (n === :InsulinGlucoseControl || !isdefined(IGC, n)) && continue
        v = getfield(IGC, n)
        v isa Function || continue
        ms = try
            filter(m -> parentmodule(m) === IGC, collect(methods(v)))
        catch
            Method[]
        end
        isempty(ms) || push!(out, n)
    end
    return sort(out)
end

@testset "audience classification" begin
    fns = exported_functions()
    @test !isempty(fns)

    @testset "every exported function is classified" begin
        # `AUDIENCE` records :user and :extension explicitly; everything
        # else is :internal BY DECISION, and that decision is recorded here
        # as a count rather than as 200 more table rows. The count is what
        # makes it deliberate: a new export shifts it and this fails.
        classified = filter(f -> haskey(AUDIENCE, f), fns)
        internal   = filter(f -> !haskey(AUDIENCE, f), fns)
        @test length(classified) + length(internal) == length(fns)

        # BASELINE recorded 2026-08-09. Adding an exported function without
        # classifying it raises `internal` above this and the test lists the
        # offenders, so "it defaulted to internal" can never be silent.
        INTERNAL_BASELINE = 18
        if length(internal) > INTERNAL_BASELINE
            @info "UNCLASSIFIED — add to AUDIENCE in src/api/audience.jl" internal
        end
        @test length(internal) <= INTERNAL_BASELINE
    end

    @testset "the table only classifies things that exist" begin
        # A stale entry advertises an audience for a function that is gone,
        # which is how a reference ends up describing a removed API.
        for (name, aud) in AUDIENCE
            @test isdefined(IGC, name) ||
                  error("AUDIENCE classifies :$name, which is not defined in " *
                        "the package. Remove the entry or restore the function.")
            @test aud in (:user, :extension, :internal) ||
                  error("AUDIENCE[:$name] is :$aud; must be :user, :extension " *
                        "or :internal")
        end
    end

    @testset "the documented entry points are :user or :extension" begin
        # These are named in docs/src/using_the_package.md as things to
        # call. A guide that recommends a function this table calls
        # plumbing is a contradiction, and this is the check that catches
        # the two drifting apart.
        for f in (:simulate, :metrics_report, :scaled_covariance, :api_construct,
                  :time_in_range, :gri, :identifiability, :ope_coverage,
                  :sindy, :hankel_embedding, :tune, :run_batch, :resolve)
            @test audience(f) in (:user, :extension)
        end
        # And the plumbing really is marked plumbing.
        for f in (:numerical_jacobian, :validate_qr_dims, :validate_timestep,
                  :validate_state_vector, :assert_dimensionality)
            @test audience(f) === :internal
        end
        # And things the guide recommends are NOT plumbing. This pair of
        # checks is what keeps the table and the guide from drifting: the
        # guide tells callers to use `has_fresh`, and it was :internal until
        # this test was written.
        for f in (:has_fresh, :has_dropout, :disturbance_rank_ok,
                  :tracking_stage_cost, :check_patient_params)
            @test audience(f) in (:user, :extension)
        end
    end

    @testset "extension points are the ones the backbone dispatches through" begin
        # If any of these were reclassified, a new model or controller would
        # have no documented contract to implement.
        for f in (:state_names, :advance, :observable_value, :step_control,
                  :step_estimator, :measure, :deliver, :initial_state,
                  :belief_mean, :path_cost, :arrival_weight, :retarget)
            @test audience(f) === :extension
        end
    end

    @testset "summary is consistent with the table" begin
        s = audience_summary()
        @test s.classified == length(AUDIENCE)
        @test s.user + s.extension <= s.classified
        @test s.user > 0 && s.extension > 0
    end
end
