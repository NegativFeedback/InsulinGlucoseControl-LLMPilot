# §1.2 (P0) — every declared control channel perturbs the trajectory.
#
# The insulin path is exercised constantly, so (a) is nearly certain. The
# value is in the parts nothing exercises:
#   (a) a nonzero u MOVES the state
#   (b) monotone in magnitude
#   (c) the SIGN is right — insulin must LOWER glucose. A sign error passes
#       (a) and (b) and would be caught by nothing else here.
#
# (c) MUST BE INTEGRATED, NOT INSTANTANEOUS. A first version tested
# `d(glucose)/dt` at t = 0 and got exactly 0.0 on all three models, which
# looked like a dead channel and is in fact correct physiology: insulin
# reaches glucose through an absorption chain (subcutaneous depot -> plasma
# -> insulin action -> glucose), so changing the INPUT cannot move the
# glucose derivative in the same instant. It moves `dIsc1/dt`. The effect
# is only visible after the chain propagates.
#   (d) no Hovorka-only channel literal survives in a DEFAULT, which is how
#       `:G_t` and `:D_g` each hid.
using InsulinGlucoseControl, Printf

MODELS = [(:hovorka, baked_hovorka((BW=70.0,))), (:bergman, baked_bergman()),
          (:uva_padova, baked_uva_padova())]
const FAILS = Ref(0)

println("── (a)(b)(c) channel reaches dynamics, monotonically, with correct sign ──")
for (mk, m) in MODELS
    nm = state_names(m); chans = control_input_names(m)
    x = [Float64(FASTING_STATE_MMOL[s]) for s in nm]
    d = zeros(length(disturbance_input_names(m)))
    obs = glucose_observable(m); gs = glucose_state(m)
    gi = findfirst(==(gs), nm)
    basal = equilibrium_basal(m)
    unit = max(basal, 1e-3)
    for (j, ch) in pairs(chans)
        f0 = continuous_rhs(m, x, zeros(length(chans)), d, 0.0)
        devs, dglu = Float64[], Float64[]
        for mult in (1.0, 5.0, 25.0)
            u = zeros(length(chans)); u[j] = mult * unit
            f = continuous_rhs(m, x, u, d, 0.0)
            push!(devs, maximum(abs, f .- f0))
            # Integrate 4 h holding this input, then read the glucose
            # OBSERVABLE relative to holding zero input.
            gz, gu = x, x
            for _ in 1:48
                gz = advance(m, gz, zeros(length(chans)), d, 0.0, 5.0)
                gu = advance(m, gu, u, d, 0.0, 5.0)
            end
            push!(dglu, observable_value(m, obs, gu) - observable_value(m, obs, gz))
        end
        moves = devs[1] > 0
        mono  = all(devs[i] < devs[i+1] for i in 1:2)
        # (c) more insulin => glucose derivative goes DOWN.
        signok = all(dglu .< 0) && all(dglu[i] > dglu[i+1] for i in 1:2)
        moves || (FAILS[] += 1); mono || (FAILS[] += 1); signok || (FAILS[] += 1)
        @printf("%-11s %-8s moves:%-5s monotone:%-5s lowers-glucose:%-5s  d(glucose)/dt %s\n",
                mk, string(ch), moves, mono, signok,
                [round(v; sigdigits=3) for v in dglu])
    end
end

println("\n── (d) Hovorka-only channel literals in defaults ──")
for (mk, m) in MODELS
    chans = control_input_names(m)
    # The API registry's actuator default and ope.jl's insulin_channel are
    # both literal `:U_i`. On a model without that channel they are wrong;
    # the question is whether they FAIL LOUDLY or silently mis-route.
    ok = :U_i in chans
    if !ok
        r = try
            ActuatorModel(m, [ChannelActuatorConfig(:U_i)]); "ACCEPTED (silent)"
        catch e
            "refused: " * first(sprint(showerror, e), 46)
        end
        @printf("%-11s has %s; ChannelActuatorConfig(:U_i) -> %s\n", mk, string(chans), r)
        startswith(r, "ACCEPTED") && (FAILS[] += 1)
    else
        @printf("%-11s has %s; the literal default happens to be correct here\n", mk, string(chans))
    end
end
println(FAILS[] == 0 ? "\nPASS" : "\nFAIL — $(FAILS[]) assertion(s)")
