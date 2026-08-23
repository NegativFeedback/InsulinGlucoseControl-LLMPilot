# gen/regenerate.jl — driver: bake models then snapshot orderings (bake first).

const HERE = @__DIR__

# Each step runs as a subprocess (not include) so entry guards fire correctly.
function step(label, path)
    println("\n", "="^70, "\n== ", label, "\n", "="^70)
    t = @elapsed run(`$(Base.julia_cmd()) --project=$HERE $path`)
    println("-- ", label, " finished in ", round(t; digits = 1), " s")
end

step("BAKE MODELS  (gen/generate.jl)", joinpath(HERE, "generate.jl"))
# AFTER baking, not before: baking can change an ordering, and a snapshot
# taken first would pin the old one and then pass its own test.
step("PIN ORDERINGS  (gen/snapshot_orderings.jl)", joinpath(HERE, "snapshot_orderings.jl"))

# AFTER baking: the probe designs integrate the BAKED model, so a stale
# artifact would design against the previous dynamics.
step("DESIGN SIGNALS  (gen/generate_signals.jl)", joinpath(HERE, "generate_signals.jl"))

println("""

$("="^70)
Regeneration complete. Verify with:

    julia --project=. -e 'using Pkg; Pkg.test(; julia_args = ["--heap-size-hint=1200M"])'

The suite checks symbolic/baked equivalence, the ordering contract, and the
committed source hashes — a stale artifact is a red test, not a surprise.
""")
