# §2.2 (P0) — `equilibrium_basal`, converted to a common unit, AGREES
# across models.
#
# This is the measurement that proved the insulin-unit fix correct, and it
# is worth pinning because it is a CROSS-CHECK rather than a self-check:
# two independently-parameterised models, asked "what insulin holds you at
# fasting glucose", should land on comparable physiology once their
# different channel units are removed. Nothing makes that true by
# construction — before `insulin_units` was declared, the same comparison
# was off by ~57x.
using InsulinGlucoseControl, Printf

const FAILS = Ref(0)
chk(ok, msg) = (ok || (FAILS[] += 1; println("  FAIL: ", msg)); ok)

rows = NamedTuple[]
for (k, m) in ((:hovorka, baked_hovorka((BW = 70.0,))),
               (:bergman, baked_bergman()),
               (:uva_padova, baked_uva_padova()))
    b   = equilibrium_basal(m)
    bw  = get(effective_patient_params(m), :BW, 70.0)
    # Convert each model's own basal into mU/min, the clinical unit.
    mu  = convert_value(insulin_unit(insulin_units(m)), MilliUnitsPerMin(), b; bw = bw)
    push!(rows, (k = k, native = b, unit = insulin_units(m), mu = mu))
    @printf("%-11s basal=%10.5f %-16s = %8.4f mU/min\n", k, b, insulin_units(m), mu)
end

# Bergman folds basal into `Ib` and needs no exogenous insulin at
# equilibrium, so it contributes 0.0 and is EXCLUDED from the agreement
# check rather than dragging the ratio to infinity. That is a structural
# property of the minimal model, recorded rather than worked around.
active = filter(r -> r.mu > 0, rows)
@printf("\nmodels with a nonzero exogenous basal: %s\n", [r.k for r in active])

if length(active) >= 2
    lo, hi = extrema(r.mu for r in active)
    ratio = hi / lo
    @printf("agreement: %.4f .. %.4f mU/min  ->  %.2fx spread\n", lo, hi, ratio)
    # 2x is the threshold: these are different published models with
    # different distribution volumes and clearance, so exact agreement is
    # not the claim. A units error would show as ~57x or ~1000x, not 1.14x.
    chk(ratio <= 2.0, "cross-model basal disagreement $(round(ratio;digits=2))x exceeds 2x")
else
    println("  (fewer than two models with exogenous basal; agreement not testable)")
end

# And the guard that catches the failure mode directly.
println("\n── check_basal_scale flags a raw weight-rule basal on a non-mU model ──")
rule_basal = 0.5 * (0.55 * 70.0) / 1440.0 * 1000.0     # mU/min, the 0.55 U/kg/day rule
u = baked_uva_padova()
r_raw  = check_basal_scale(u, rule_basal)
r_conv = check_basal_scale(u, default_therapy(u).basal_rate)
@printf("  raw rule %.3f -> ratio %.2f (flagged: %s)\n", rule_basal, r_raw, r_raw > 10)
@printf("  converted    -> ratio %.2f (flagged: %s)\n", r_conv, r_conv > 10)
chk(r_raw > 10.0,  "raw mU/min rule must be flagged on a pmol/kg/min model")
# THE GUARD IS TWO-SIDED — it flags ratio > 10 OR ratio < 1/10 — so
# asserting only the upper bound would pass a basal that is 20x too SMALL.
# That is not hypothetical: the measured converted ratio is 0.05.
chk(1/10 <= r_conv <= 10.0,
    "converted basal ratio $(round(r_conv;digits=3)) is outside the guard band " *
    "[0.1, 10]; the therapy basal is $(round(1/r_conv;digits=1))x BELOW the " *
    "model's own equilibrium")

println()
println(FAILS[] == 0 ?
    "PASS — models agree on basal once units are removed; the guard still flags the raw rule." :
    "FAIL — $(FAILS[]) assertion(s)")
