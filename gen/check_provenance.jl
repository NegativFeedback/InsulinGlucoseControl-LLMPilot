# gen/check_provenance.jl — CI guard for baked artifacts (source + toolchain drift).

include(joinpath(@__DIR__, "generate.jl"))

const CONST_RE = r"^const\s+(\w+)\s*=\s*(.+)$"m

""" extract_consts(path) -> Dict{String,String} — emitted consts by category. """
function extract_consts(path::AbstractString)
    out = Dict{String,String}()
    for m in eachmatch(CONST_RE, read(path, String))
        out[m.captures[1]] = strip(m.captures[2])
    end
    return out
end

function check_hashes()
    expected = source_hash(String.(SRC_FILES))
    files = filter(f -> endswith(f, "_baked.jl"), readdir(OUT_DIR; join = true))
    if isempty(files)
        @error "No generated artifacts in $OUT_DIR. Run gen/generate.jl first."
        return false
    end
    ok = true
    for f in files
        banner = match(Regex("SourceHash : (\\w+)"), read(f, String))
        if banner === nothing
            @error "No SourceHash banner; regenerate this artifact." file = f
            ok = false
        elseif banner.captures[1] != expected
            got = banner.captures[1]
            msg = "STALE artifact - symbolic source changed since generation. " *
                  "Regenerate: julia --project=gen gen/generate.jl"
            @error msg file = f found = got expected = expected
            ok = false
        end
    end
    if ok
        @info "Source hash OK" files = length(files) hash = expected
    end
    return ok
end

""" check_regeneration() -> Bool — regenerate to scratch and compare to committed. """
function check_regeneration()
    tmp = mktempdir()
    try
        hash = source_hash(String.(SRC_FILES))
        sys = InsulinGlucoseControl.HovorkaModel_sys
        fresh = emit_julia(sys, "hovorka", hash; out_dir = tmp)
        committed = joinpath(OUT_DIR, "hovorka_baked.jl")

        if !isfile(committed)
            @error "Nothing committed to compare against." expected = committed
            return false
        end

        a = extract_consts(committed)
        b = extract_consts(fresh)
        ok = true

        # Ordering first.
        for key in ("HOVORKA_STATES", "HOVORKA_PARAMS")
            if get(a, key, nothing) != get(b, key, nothing)
                msg = """
                $key CHANGED under regeneration with an UNCHANGED source.
                This is toolchain drift: a dependency now orders or names
                things differently. Every state vector in this package is
                built by name against this ordering, so the response is to
                regenerate AND re-run the equivalence tests - never to edit
                the artifact by hand.
                """
                @error msg committed = get(a, key, "<absent>") regenerated = get(b, key, "<absent>")
                ok = false
            end
        end

        for key in union(keys(a), keys(b))
            if key in ("HOVORKA_STATES", "HOVORKA_PARAMS")
                continue
            end
            if get(a, key, nothing) != get(b, key, nothing)
                @warn "$key differs under regeneration." committed = get(a, key, "<absent>") regenerated = get(b, key, "<absent>")
                ok = false
            end
        end

        # Bodies: strip the provenance banner, which legitimately carries
        # Julia and MTK versions and so differs across toolchains without
        # implying any semantic change.
        strip_banner(p) = replace(read(p, String), r"^# =+.*?# =+\n\n"s => "")
        if strip_banner(committed) != strip_banner(fresh)
            @warn "Generated BODY differs beyond the constants above. " *
                  "Regenerate and inspect the diff before committing."
            ok = false
        end

        if ok
            @info "Regeneration is a no-op - artifacts are current."
        end
        return ok
    finally
        rm(tmp; recursive = true, force = true)
    end
end

function main()
    ok = check_hashes()
    if "--regen" in ARGS
        ok = ok & check_regeneration()
    else
        @info "Skipping regeneration check (pass --regen to enable). " *
              "Hash checking alone cannot detect toolchain drift."
    end
    return ok
end

if abspath(PROGRAM_FILE) == @__FILE__
    main() || exit(1)
end
