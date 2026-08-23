# Is the 4.2 steady-state offset a TUNING issue?
# Hovorka's slowest modes: tmaxI = 55 min, 1/ka1 = 166 min. A 6-step
# horizon at dt = 5 is 30 min -- shorter than the time for the controller's
# own insulin to act. Sweep the horizon; if the offset collapses, it is
# configuration, not structure.
using InsulinGlucoseControl, LinearAlgebra, Random, Statistics
const IGC = InsulinGlucoseControl
say(x) = (println(stdout, x); flush(stdout))

m = baked_hovorka(); scen = scenario(:fasting); r = resolve(scen, m)
sen = SensorModel(m, [StateSensorConfig(glucose_observable(m), scen.dt;
                       noise_model = GaussianNoise(0.05))])
act = ActuatorModel(m, [ChannelActuatorConfig(first(control_input_names(m)))])
Q = scaled_covariance(m, 0.01)
R = Matrix(0.01*I, length(sensed_names(sen)), length(sensed_names(sen)))
TGT = 5.0

function final_g(ctrl, cst)
    est = EKFConfig(m, sen, Q, R)
    tr = simulate(m, ctrl, cst, sen, act, est,
                  initial_state(est, copy(r.x0), scaled_covariance(m, 0.1)),
                  r.patient, r.profile, scen.tspan, scen.dt;
                  rng = MersenneTwister(scen.seed), label = "h")
    g = IGC._glucose_series(tr, :y); mean(g[max(1,end-24):end])
end

say("Hovorka time constants: tmaxI = 55 min, 1/ka1 = 166 min, 1/ka3 = 33 min")
say("target = $TGT mmol/L; equilibrium basal = $(round(equilibrium_basal(m); sigdigits=6)) mU/min\n")
say("NMPC horizon sweep (dt = $(scen.dt) min):")
for h in (6, 12, 24, 36, 48)
    try
        g = final_g(NMPCController(m, h, scen.dt, TGT), NMPCState(h))
        say("  horizon $(rpad(h,3)) = $(rpad(Int(h*scen.dt),4)) min -> g = $(rpad(round(g;sigdigits=4),8)) offset = $(round(g-TGT;sigdigits=3))")
    catch e
        say("  horizon $h SKIP: " * first(sprint(showerror,e), 70))
    end
end

say("\nBasalBolus default basal vs the model's equilibrium:")
bb = BasalBolusController(m)
for f in propertynames(bb)
    v = getproperty(bb, f)
    v isa Real && say("  $(rpad(string(f),14)) = $(round(Float64(v); sigdigits=6))")
end
say("  equilibrium_basal = $(round(equilibrium_basal(m); sigdigits=6))")
say("\nSWEEP DONE")
