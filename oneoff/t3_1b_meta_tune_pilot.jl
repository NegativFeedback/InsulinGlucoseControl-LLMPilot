# META-TUNE PILOT — shape-finding, not a result.
# NMPC + MHE, one scenario, 4 weightings, 10 inner iterations.
using InsulinGlucoseControl, LinearAlgebra, Random
const IGC = InsulinGlucoseControl
say(x) = (println(stdout, x); flush(stdout))

m    = baked_hovorka()
scen = scenario(:single_meal)
r    = resolve(scen, m)
sen  = SensorModel(m, [StateSensorConfig(glucose_observable(m), 5.0;
                        noise_model = GaussianNoise(0.1))])
act  = ActuatorModel(m, [ChannelActuatorConfig(first(control_input_names(m)))])

# 12 h rather than the scenario's full span: this run asks whether the
# control score MOVES with the weighting, not what the best weighting is.
TSPAN = (0.0, 720.0); DT = scen.dt

# The inner tune's parameter surface. The arrival-weight scale is the
# point: O10 identified the identity default as what breaks MHE, so the
# search must be able to reach it.
function build(p)
    Q  = scaled_covariance(m, p[1])
    R  = Matrix(p[2] * I, length(sensed_names(sen)), length(sensed_names(sen)))
    Pi = inv(scaled_covariance(m, p[3]))
    ctrl = NMPCController(m, 6, DT, r.target)
    est  = MHEConfig(m, sen, Q, R, 5; arrival_weight = Pi)
    return (ctrl, est)
end

x0    = [0.01, 0.01, 0.1]
lower = [1e-4, 1e-4, 1e-3]
upper = [1.0,  1.0,  10.0]

say("locked Q1=0.45 Q2=0.30; baseline params $x0  |  tspan $TSPAN  dt $DT")
res = IGC.meta_tune_state_weights(; model = m, sensor = sen, actuator = act,
        patient = r.patient, profile = r.profile,
        build = build, x0 = x0,
        control_weights = Dict(:out_of_range => 1.0),
        n_samples = 5, inner_iterations = 10, concentration = 0.6,
        # Q1/Q2 ARE THE CONTROL-RELEVANT STATES: accessible and inaccessible
        # glucose mass are what determine plasma glucose, which is what the
        # controller acts on. Lock them at 75% of the weight and let the
        # search vary only the remaining 25% across the other eight states.
        locked = Dict(:Q1 => 0.45, :Q2 => 0.30),
        tspan = TSPAN, dt = DT, lower = lower, upper = upper,
        rng = MersenneTwister(11), verbose = true)

say("\n=== RESULTS (best control first) ===")
isempty(res) && say("  no samples completed")
for (i, rr) in enumerate(res)
    top = sort(collect(rr.weights); by = last, rev = true)[1:min(3, end)]
    say("  #$i control=$(round(rr.control_score; sigdigits=6))  " *
        "baseline=$(round(rr.baseline; sigdigits=6))  " *
        "ratio=$(round(rr.control_score / rr.baseline; sigdigits=4))")
    say("      params=$(round.(rr.params; sigdigits=4))")
    say("      top states: " * join(["$(k)=$(round(v;digits=3))" for (k,v) in top], ", "))
end
if !isempty(res)
    sc = [rr.control_score for rr in res]
    say("\n  spread across weightings: min=$(round(minimum(sc);sigdigits=6)) " *
        "max=$(round(maximum(sc);sigdigits=6)) " *
        "relative=$(round((maximum(sc)-minimum(sc))/max(abs(minimum(sc)),eps());sigdigits=4))")
end
say("\nMETA PILOT DONE")
