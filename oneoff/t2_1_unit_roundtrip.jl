# §2.1 (P0) — every declared unit pair round-trips, and the ones that
# cannot be done without extra information REFUSE rather than guess.
#
# Two claims, and the second is the one that matters:
#
#   (a) `convert_value(to, from, convert_value(from, to, x)) ≈ x` for every
#       declared pair, so no conversion silently loses or scales.
#   (b) A conversion needing information the caller did not supply THROWS.
#       Insulin quantity<->rate needs `dt`; anything per-kilogram needs
#       `bw`. Defaulting either would be a silent dosing error — the exact
#       failure mode that put 13.368 mU/min into a pmol/kg/min channel and
#       drove glucose to -14.6 mg/dL without erroring.
using InsulinGlucoseControl, Printf

const FAILS = Ref(0)
chk(ok, msg) = (ok || (FAILS[] += 1; println("  FAIL: ", msg)); ok)

println("── (a) glucose round-trips ──")
for (f, t) in ((MmolPerL(), MgPerDl()), (MgPerDl(), MmolPerL()),
               (MmolPerL(), MmolPerL()), (MgPerDl(), MgPerDl()))
    for x in (0.0, 1.0, 5.5, 100.0, 400.0)
        rt = convert_value(t, f, convert_value(f, t, x))
        chk(isapprox(rt, x; rtol = 1e-12, atol = 1e-12),
            "glucose $(typeof(f))->$(typeof(t)) x=$x rt=$rt")
    end
end
@printf("  %s -> %s  50 g equivalent: 5.5 mmol/L = %.4f mg/dL\n",
        "MmolPerL", "MgPerDl", convert_value(MmolPerL(), MgPerDl(), 5.5))

println("── (a) insulin RATE round-trips (no dt needed) ──")
for (f, t) in ((MilliUnitsPerMin(), UnitsPerMin()), (UnitsPerMin(), MilliUnitsPerMin()))
    for x in (0.0, 1.0, 13.368, 1000.0)
        rt = convert_value(t, f, convert_value(f, t, x))
        chk(isapprox(rt, x; rtol = 1e-12, atol = 1e-12), "insulin rate x=$x rt=$rt")
    end
end

println("── (a) per-kilogram round-trips, WITH bw ──")
for bw in (50.0, 70.0, 120.0), x in (0.0, 0.126, 13.368)
    fwd = convert_value(MilliUnitsPerMin(), PmolPerKgPerMin(), x; bw = bw)
    rt  = convert_value(PmolPerKgPerMin(), MilliUnitsPerMin(), fwd; bw = bw)
    chk(isapprox(rt, x; rtol = 1e-10, atol = 1e-12), "pmol/kg/min bw=$bw x=$x rt=$rt")
end
@printf("  1 mU/min at 70 kg = %.6f pmol/kg/min  (6 pmol per mU / 70)\n",
        convert_value(MilliUnitsPerMin(), PmolPerKgPerMin(), 1.0; bw = 70.0))

println("── (a) meal round-trips ──")
for (f, t) in ((MmolGlucose(), MgGlucose()), (MgGlucose(), MmolGlucose()))
    for x in (0.0, 1.0, 277.0, 50000.0)
        rt = convert_value(t, f, convert_value(f, t, x))
        chk(isapprox(rt, x; rtol = 1e-12, atol = 1e-12), "meal x=$x rt=$rt")
    end
end
@printf("  50 g = %.1f mmol = %.1f mg\n",
        meal_amount(baked_hovorka((BW=70.0,)), 50.0),
        meal_amount(baked_uva_padova(), 50.0))

println("── (b) missing information is REFUSED, not defaulted ──")
refuses(f) = try; f(); false; catch; true; end
chk(refuses(() -> convert_value(MilliUnitsPerMin(), PmolPerKgPerMin(), 1.0)),
    "per-kg conversion without bw must throw")
chk(refuses(() -> convert_value(PmolPerKgPerMin(), MilliUnitsPerMin(), 1.0)),
    "per-kg conversion (reverse) without bw must throw")
chk(refuses(() -> convert_value(InternationalUnits(), MilliUnitsPerMin(), 4.0)),
    "quantity->rate without dt must throw")
chk(refuses(() -> convert_value(MilliUnitsPerMin(), InternationalUnits(), 4.0)),
    "rate->quantity without dt must throw")
chk(refuses(() -> glucose_unit(:not_a_unit)), "unknown glucose unit must throw")
chk(refuses(() -> insulin_unit(:not_a_unit)), "unknown insulin unit must throw")
chk(refuses(() -> meal_unit(:not_a_unit)),    "unknown meal unit must throw")
println("  all seven refusals behave")

println("── (b) identities need no extra information ──")
for u in (MilliUnitsPerMin(), UnitsPerMin(), InternationalUnits(), PmolPerKgPerMin())
    chk(convert_value(u, u, 3.0) == 3.0, "identity $(typeof(u))")
end

println()
println(FAILS[] == 0 ?
    "PASS — every declared pair round-trips; every under-determined conversion refuses." :
    "FAIL — $(FAILS[]) assertion(s)")
