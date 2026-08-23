# one-off 4.2 — does each controller RESPOND TO ITS SETPOINT?
# Move the target, assert steady-state glucose moves WITH it. Fasting (no
# meal) so the steady state is clean and the only driver is the setpoint.
using InsulinGlucoseControl, LinearAlgebra, Random, Statistics
const IGC = InsulinGlucoseControl
say(x) = (println(stdout, x); flush(stdout))

m    = baked_hovorka()
scen = scenario(:fasting)
r    = resolve(scen, m)
sen  = SensorModel(m, [StateSensorConfig(glucose_observable(m), scen.dt;
                        noise_model = GaussianNoise(0.05))])
act  = ActuatorModel(m, [ChannelActuatorConfig(first(control_input_names(m)))])
Q = scaled_covariance(m, 0.01)
R = Matrix(0.01*I, length(sensed_names(sen)), length(sensed_names(sen)))

function final_g(ctrl, cst)
    est = EKFConfig(m, sen, Q, R)
    tr = simulate(m, ctrl, cst, sen, act, est,
                  initial_state(est, copy(r.x0), scaled_covariance(m, 0.1)),
                  r.patient, r.profile, scen.tspan, scen.dt;
                  rng = MersenneTwister(scen.seed), label = "t42")
    g = IGC._glucose_series(tr, :y)
    return mean(g[max(1, end-24):end])       # last ~2 h
end

say("model hovorka; fasting; targets 5.0 vs 8.0 mmol/L\n")
for (cn, mk) in (("NMPC",       t -> (NMPCController(m, 6, scen.dt, t), NMPCState(6))),
                 ("APID",       t -> (c = APIDController(m, t, scen.dt); (c, initial_state(c)))),
                 ("BasalBolus", t -> (c = BasalBolusController(m); (c, initial_state(c)))))
    try
        lo = final_g(mk(5.0)...)
        hi = final_g(mk(8.0)...)
        d  = hi - lo
        v  = d > 0.3 ? "TRACKS SETPOINT" : (d > -0.3 ? "IGNORES SETPOINT" : "INVERTED")
        say("  $(rpad(cn,11)) g(target=5.0)=$(rpad(round(lo;sigdigits=4),8)) " *
            "g(target=8.0)=$(rpad(round(hi;sigdigits=4),8)) Δ=$(rpad(round(d;sigdigits=3),8)) $v")
    catch e
        say("  $(rpad(cn,11)) SKIP: " * first(sprint(showerror,e), 80))
    end
end
say("\n4.2 DONE")
