# §1.4 (P1) — no Hovorka-only name survives in a functional position.
#
# `:G_t`, `:D_g`, `:U_i`, `:Q1` etc. exist only on Hovorka. Each one used
# as a DEFAULT or a COMPARISON outside the model files is a latent
# Hovorka-only assumption — the shape of `:G_t` as a package-wide
# observable default, `[:U_i]` as a hardcoded channel list, and `:D_g` as a
# literal meal-channel match, all of which shipped.
#
# The set is COMPUTED, not written down: whatever is on Hovorka and on
# neither other model. A model added later changes the set automatically.
using InsulinGlucoseControl, Printf

h = baked_hovorka((BW=70.0,)); b = baked_bergman(); u = baked_uva_padova()
names_of(m) = Set(vcat(state_names(m), observable_names(m),
                       control_input_names(m), disturbance_input_names(m)))
only_hov = sort(collect(setdiff(names_of(h), union(names_of(b), names_of(u)))))
@printf("Hovorka-only names (%d): %s\n\n", length(only_hov), join(only_hov, " "))

# The live check: for a trace carrying EVERY observable, does the plotting
# path select the model's actual glucose series?
P = InsulinGlucoseControl
fails = 0
println("── glucose-series selection, trace carrying every observable ──")
for (mk, m) in ((:hovorka, h), (:bergman, b), (:uva_padova, u))
    y = Dict(o => [1.0, 2.0] for o in observable_names(m))
    got = P._glucose_key(y, m)
    want = glucose_observable(m)
    sorted_first = first(sort!(collect(keys(y))))
    got == want || (fails += 1)
    @printf("%-11s want=%-6s got=%-6s   (alphabetical fallback would give %-6s %s)\n",
            mk, want, got, sorted_first,
            sorted_first == want ? "— right by luck" : "— WRONG")
end

# And with no model attached, the fallback must still be defensible.
println("\n── no model attached: :G_t then alphabetical, documented ──")
@printf("hovorka-shaped y, model=nothing -> %s\n",
        P._glucose_key(Dict(:G_t => [1.0], :G1 => [1.0]), nothing))

# The metric vocabulary is built from a probe trace; it must not depend on
# a Hovorka-only observable name.
println("\n── metric vocabulary is model-correct ──")
for (mk, m) in ((:hovorka, h), (:bergman, b), (:uva_padova, u))
    @printf("%-11s available_metrics = %d\n", mk, length(available_metrics(m)))
end
println(fails == 0 ? "\nPASS — selection is model-driven, not literal." :
                     "\nFAIL — $fails model(s) selected the wrong series.")
