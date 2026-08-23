# test/test_doc_hooks.jl — tex/code linkage (TEX: tags ↔ \\codeanchor).

using Test

const REPO    = dirname(@__DIR__)
const TEXFILE = joinpath(REPO, "tex", "main.tex")

# \\codeanchor pattern (may wrap across lines).
const ANCHOR_RE = r"\\codeanchor\{(.*?)\}\{(.*?)\}\{(TEX:[a-z0-9-]+)\}"s

# Tags that are convention examples in the tex, not real anchors.
const CONVENTION_EXAMPLES = Set(["TEX:tag-name", "TEX:foo"])

detex(p) = strip(replace(p, "\\_" => "_", "\\" => ""))

@testset "documentation hooks" begin
    @test isfile(TEXFILE)
    tex = read(TEXFILE, String)
    anchors = collect(eachmatch(ANCHOR_RE, tex))
    @test !isempty(anchors)

    src_tags = Set{String}()
    for (root, _, files) in walkdir(joinpath(REPO, "src")),
        f in files
        endswith(f, ".jl") || continue
        for m in eachmatch(r"TEX:[a-z0-9-]+", read(joinpath(root, f), String))
            push!(src_tags, m.match)
        end
    end
    @test !isempty(src_tags)

    @testset "every code anchor names a file that exists" begin
        for a in anchors
            a[3] in CONVENTION_EXAMPLES && continue
            path = detex(a[2])
            @test isfile(joinpath(REPO, path)) ||
                  error("codeanchor $(a[3]) names $path, which does not exist")
        end
    end

    @testset "every anchored file references its tag back" begin
        # THE DIRECTION THAT WAS UNCHECKED. Without this, a derivation can
        # exist for a file whose reader will never learn of it.
        for a in anchors
            a[3] in CONVENTION_EXAMPLES && continue
            path = detex(a[2]); tag = a[3]
            full = joinpath(REPO, path)
            isfile(full) || continue      # reported by the testset above
            @test occursin(tag, read(full, String)) ||
                  error("tex anchors $tag to $path, but $path never mentions " *
                        "$tag. Add a back-reference comment near the top of " *
                        "the file: `# <what it covers>:  tex/main.tex [$tag]`")
        end
    end

    @testset "every tag used in code has a section in the tex" begin
        for tag in sort(collect(src_tags))
            @test occursin(tag, tex) ||
                  error("source code references $tag, but tex/main.tex has no " *
                        "such tag. Either write the section or drop the " *
                        "reference — a pointer to nothing is worse than none.")
        end
    end

    @testset "tags are not silently duplicated across sections" begin
        # Two sections claiming one tag makes the back-reference ambiguous:
        # a reader following it cannot tell which derivation was meant.
        seen = Dict{String,Int}()
        for a in anchors
            seen[a[3]] = get(seen, a[3], 0) + 1
        end
        dupes = [t for (t, n) in seen if n > 1 && !(t in CONVENTION_EXAMPLES)]
        @test isempty(dupes) ||
              error("these tags anchor more than one section: $(sort(dupes))")
    end
end
