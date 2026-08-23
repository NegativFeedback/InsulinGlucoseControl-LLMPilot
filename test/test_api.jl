# test/test_api.jl — native and C-ABI surfaces (`src/api/`).
# Tests function bodies and error codes with real pointers (same path as the
# built library). Does not test the built library itself.

using Test
using InsulinGlucoseControl
const IGC = InsulinGlucoseControl

const API_M  = baked_hovorka((BW = 70.0,))
const API_X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                     :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[s] for s in state_names(API_M)]

@testset "native API" begin
    @testset "every entry point returns the documented shape" begin
        n  = length(state_names(API_M))
        np = length(parameter_names(API_M))
        dx = IGC.api_advance(API_M, API_X0, 10.0, 0.0, 0.0, 5.0)
        @test dx isa Vector{Float64}
        @test length(dx) == n
        @test all(isfinite, dx)
        @test IGC.api_observable(API_M, :G_t, API_X0) isa Float64
        @test size(IGC.api_linearize(API_M, API_X0, 10.0, 0.0, 0.0)) == (n, n)
        @test size(IGC.api_discrete_jacobian(API_M, API_X0, 10.0, 0.0, 0.0, 5.0)) == (n, n)
        @test size(IGC.api_parameter_jacobian(API_M, API_X0, 10.0, 0.0, 0.0)) == (n, np)
    end

    @testset "api_advance agrees with advance" begin
        # API layer is a thin shim — divergence = wrong physics for cross-language callers.
        direct = advance(API_M, API_X0, [10.0], [0.0], 0.0, 5.0)
        @test IGC.api_advance(API_M, API_X0, 10.0, 0.0, 0.0, 5.0) ≈ direct
    end

    @testset "observable is addressed by NAME, and a bad name is refused" begin
        # Name-addressed; index ordering traps cross-language callers.
        @test IGC.api_observable(API_M, :G_t, API_X0) ≈
              API_X0[findfirst(==(:Q1), state_names(API_M))] / (0.16 * 70)
        @test_throws Exception IGC.api_observable(API_M, :not_a_state, API_X0)
    end
end

@testset "C ABI (called from Julia with real pointers)" begin

    @testset "handle lifecycle" begin
        h = IGC._register!(API_M)
        @test h isa Cint && h > 0
        @test IGC._lookup(h) === API_M
        @test IGC.igc_model_release(h) == IGC.IGC_OK
        # Released handle must be rejected.
        nx = Ref{Cint}(0)
        @test IGC.igc_state_count(h, Base.unsafe_convert(Ptr{Cint}, nx)) ==
              IGC.IGC_ERR_INVALID_HANDLE
        @test IGC.igc_model_release(h) == IGC.IGC_ERR_INVALID_HANDLE
        # Distinct handles per registration.
        a, b = IGC._register!(API_M), IGC._register!(API_M)
        @test a != b
        IGC.igc_model_release(a); IGC.igc_model_release(b)
    end

    @testset "igc_state_count" begin
        h = IGC._register!(API_M)
        nx = Ref{Cint}(0)
        @test IGC.igc_state_count(h, Base.unsafe_convert(Ptr{Cint}, nx)) == IGC.IGC_OK
        @test nx[] == length(state_names(API_M))
        IGC.igc_model_release(h)
    end

    @testset "igc_advance writes into the caller's buffer" begin
        h  = IGC._register!(API_M)
        xs = copy(API_X0); out = fill(NaN, length(API_X0))
        rc = GC.@preserve xs out IGC.igc_advance(h, pointer(xs), Cint(length(xs)),
                                                  10.0, 0.0, 0.0, 5.0, pointer(out))
        @test rc == IGC.IGC_OK
        @test all(isfinite, out)
        @test out ≈ IGC.api_advance(API_M, API_X0, 10.0, 0.0, 0.0, 5.0)
        # Input buffer must not be mutated (C callers reuse buffers).
        @test xs == API_X0
        IGC.igc_model_release(h)
    end

    @testset "argument validation returns codes, never throws across the boundary" begin
        # Exceptions must not escape to C; _guard converts to return codes.
        h  = IGC._register!(API_M)
        xs = copy(API_X0); out = zeros(length(API_X0))
        rc = GC.@preserve xs out IGC.igc_advance(h, pointer(xs), Cint(3),
                                                  10.0, 0.0, 0.0, 5.0, pointer(out))
        @test rc == IGC.IGC_ERR_INVALID_ARGUMENT
        nx = Ref{Cint}(0)
        @test IGC.igc_state_count(Cint(999999),
                                   Base.unsafe_convert(Ptr{Cint}, nx)) ==
              IGC.IGC_ERR_INVALID_HANDLE
        IGC.igc_model_release(h)
    end

    @testset "igc_observable takes a NUL-terminated name" begin
        h  = IGC._register!(API_M)
        xs = copy(API_X0); nb = Vector{UInt8}("G_t\0"); ov = Ref{Cdouble}(0.0)
        rc = GC.@preserve nb xs ov IGC.igc_observable(h, Ptr{Cchar}(pointer(nb)),
                pointer(xs), Cint(length(xs)), Base.unsafe_convert(Ptr{Cdouble}, ov))
        @test rc == IGC.IGC_OK
        @test ov[] ≈ IGC.api_observable(API_M, :G_t, API_X0)
        bad = Vector{UInt8}("not_a_state\0")
        rc2 = GC.@preserve bad xs ov IGC.igc_observable(h, Ptr{Cchar}(pointer(bad)),
                pointer(xs), Cint(length(xs)), Base.unsafe_convert(Ptr{Cdouble}, ov))
        @test rc2 != IGC.IGC_OK
        IGC.igc_model_release(h)
    end

    @testset "error messages are retrievable and buffer-safe" begin
        nx = Ref{Cint}(0)
        IGC.igc_state_count(Cint(424242), Base.unsafe_convert(Ptr{Cint}, nx))
        buf = zeros(UInt8, 512)
        rc = GC.@preserve buf IGC.igc_last_error_message(Ptr{Cchar}(pointer(buf)),
                                                          Cint(length(buf)))
        # Returns byte count (snprintf-style), not IGC_OK.
        @test rc > 0
        msg = String(copy(buf))
        @test rc == length(strip(replace(msg, '\0' => ' ')))
        @test !isempty(strip(replace(msg, '\0' => ' ')))
        # Small buffer must report IGC_ERR_BUFFER_TOO_SMALL, not overrun.
        tiny = zeros(UInt8, 4)
        rc2 = GC.@preserve tiny IGC.igc_last_error_message(Ptr{Cchar}(pointer(tiny)),
                                                            Cint(length(tiny)))
        @test rc2 == IGC.IGC_ERR_BUFFER_TOO_SMALL
    end
end

@testset "C ABI — entry points added 2026-08-05" begin

    @testset "igc_version reports the ABI version" begin
        buf = zeros(UInt8, 64)
        n = GC.@preserve buf IGC.igc_version(Ptr{Cchar}(pointer(buf)), Cint(64))
        @test n > 0
        @test first(String(copy(buf)), n) == IGC.IGC_ABI_VERSION
        tiny = zeros(UInt8, 2)
        @test GC.@preserve tiny IGC.igc_version(Ptr{Cchar}(pointer(tiny)), Cint(2)) ==
              IGC.IGC_ERR_BUFFER_TOO_SMALL
    end

    @testset "igc_model_create is the entrance that did not exist" begin
        # Entrance for C callers to obtain a handle (added 2026-08-05).
        nm = Vector{UInt8}("hovorka\0"); pn = Vector{UInt8}("BW,S_IT\0")
        pv = [70.0, 0.005]; h = Ref{Cint}(0)
        rc = GC.@preserve nm pn pv h IGC.igc_model_create(Ptr{Cchar}(pointer(nm)),
                Ptr{Cchar}(pointer(pn)), pointer(pv), Cint(2),
                Base.unsafe_convert(Ptr{Cint}, h))
        @test rc == IGC.IGC_OK
        @test h[] > 0
        # Params must reach the model.
        m = IGC._lookup(h[])
        @test m.patient_params.BW == 70.0
        @test m.patient_params.S_IT == 0.005
        @test IGC.igc_model_release(h[]) == IGC.IGC_OK

        # Defaults: nparams=0 with NULL pointers.
        rc = GC.@preserve nm h IGC.igc_model_create(Ptr{Cchar}(pointer(nm)),
                Ptr{Cchar}(C_NULL), Ptr{Cdouble}(C_NULL), Cint(0),
                Base.unsafe_convert(Ptr{Cint}, h))
        @test rc == IGC.IGC_OK
        IGC.igc_model_release(h[])

        for (label, mname) in (("bergman", "bergman"), ("uva_padova", "uva_padova"))
            b = Vector{UInt8}(mname * "\0")
            rc = GC.@preserve b h IGC.igc_model_create(Ptr{Cchar}(pointer(b)),
                    Ptr{Cchar}(C_NULL), Ptr{Cdouble}(C_NULL), Cint(0),
                    Base.unsafe_convert(Ptr{Cint}, h))
            @test rc == IGC.IGC_OK
            IGC.igc_model_release(h[])
        end

        # Failures return codes, not exceptions.
        bad = Vector{UInt8}("nosuchmodel\0")
        @test GC.@preserve bad h IGC.igc_model_create(Ptr{Cchar}(pointer(bad)),
                Ptr{Cchar}(C_NULL), Ptr{Cdouble}(C_NULL), Cint(0),
                Base.unsafe_convert(Ptr{Cint}, h)) == IGC.IGC_ERR_INVALID_ARGUMENT
        eb = zeros(UInt8, 256)
        n = GC.@preserve eb IGC.igc_last_error_message(Ptr{Cchar}(pointer(eb)), Cint(256))
        @test occursin("hovorka", first(String(copy(eb)), n))   # lists known names
        @test GC.@preserve h IGC.igc_model_create(Ptr{Cchar}(C_NULL), Ptr{Cchar}(C_NULL),
                Ptr{Cdouble}(C_NULL), Cint(0),
                Base.unsafe_convert(Ptr{Cint}, h)) == IGC.IGC_ERR_INVALID_ARGUMENT
        # nparams/name-list mismatch is an error, not truncation.
        pn2 = Vector{UInt8}("BW\0")
        @test GC.@preserve nm pn2 pv h IGC.igc_model_create(Ptr{Cchar}(pointer(nm)),
                Ptr{Cchar}(pointer(pn2)), pointer(pv), Cint(2),
                Base.unsafe_convert(Ptr{Cint}, h)) == IGC.IGC_ERR_INVALID_ARGUMENT
    end

    @testset "igc_state_name exposes the real storage order" begin
        # Exposes storage order to foreign callers (≠ published equation order).
        h = IGC._register!(API_M)
        nx = Ref{Cint}(0); IGC.igc_state_count(h, Base.unsafe_convert(Ptr{Cint}, nx))
        got = String[]
        for i in 1:nx[]
            b = zeros(UInt8, 32)
            n = GC.@preserve b IGC.igc_state_name(h, Cint(i), Ptr{Cchar}(pointer(b)), Cint(32))
            @test n > 0
            push!(got, first(String(copy(b)), n))
        end
        @test got == String.(state_names(API_M))
        @test got[findfirst(==("Q1"), got)] == "Q1"
        @test findfirst(==("Q1"), got) != 1          # not the published order
        @test IGC.igc_state_name(h, Cint(0), Ptr{Cchar}(C_NULL), Cint(32)) ==
              IGC.IGC_ERR_INVALID_ARGUMENT
        @test IGC.igc_state_name(h, Cint(99), Ptr{Cchar}(C_NULL), Cint(32)) ==
              IGC.IGC_ERR_INVALID_ARGUMENT
        tiny = zeros(UInt8, 1)
        @test GC.@preserve tiny IGC.igc_state_name(h, Cint(1), Ptr{Cchar}(pointer(tiny)),
                Cint(1)) == IGC.IGC_ERR_BUFFER_TOO_SMALL
        IGC.igc_model_release(h)
    end

    @testset "REGRESSION: _guard passes a Cint result through" begin
        # _guard must pass through Cint byte-count returns, not flatten to IGC_OK.
        h = IGC._register!(API_M)
        b = zeros(UInt8, 32)
        n = GC.@preserve b IGC.igc_state_name(h, Cint(1), Ptr{Cchar}(pointer(b)), Cint(32))
        @test n == length(String(state_names(API_M)[1]))
        @test n != IGC.IGC_OK
        IGC.igc_model_release(h)
    end

    @testset "igc_advance_n is channel-generic" begin
        h = IGC._register!(API_M)
        nc = Ref{Cint}(0)
        @test IGC.igc_control_input_count(h, Base.unsafe_convert(Ptr{Cint}, nc)) == IGC.IGC_OK
        @test nc[] == length(control_input_names(API_M))
        xs = copy(API_X0); out = fill(NaN, length(API_X0))
        uv = [10.0]; dv = zeros(length(disturbance_input_names(API_M)))
        rc = GC.@preserve xs uv dv out IGC.igc_advance_n(h, pointer(xs), Cint(length(xs)),
                pointer(uv), Cint(length(uv)), pointer(dv), Cint(length(dv)),
                0.0, 5.0, pointer(out))
        @test rc == IGC.IGC_OK
        @test all(isfinite, out)
        # Must agree with scalar form on single-channel model.
        sc = fill(NaN, length(API_X0))
        GC.@preserve xs sc IGC.igc_advance(h, pointer(xs), Cint(length(xs)),
                                            10.0, 0.0, 0.0, 5.0, pointer(sc))
        @test out ≈ sc
        @test xs == API_X0                       # input not mutated
        # Channel-count mismatches refused, not truncated.
        @test GC.@preserve xs uv dv out IGC.igc_advance_n(h, pointer(xs), Cint(length(xs)),
                pointer(uv), Cint(5), pointer(dv), Cint(length(dv)), 0.0, 5.0,
                pointer(out)) == IGC.IGC_ERR_INVALID_ARGUMENT
        @test GC.@preserve xs uv dv out IGC.igc_advance_n(h, pointer(xs), Cint(length(xs)),
                pointer(uv), Cint(length(uv)), pointer(dv), Cint(9), 0.0, 5.0,
                pointer(out)) == IGC.IGC_ERR_INVALID_ARGUMENT
        IGC.igc_model_release(h)
    end
end
