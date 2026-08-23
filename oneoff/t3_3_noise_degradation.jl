# one-off 3.3 — do estimators degrade gracefully as sensor noise grows?
#
# ASSERTED ON THE OBSERVED STATES, not in aggregate. 3.1 measured eight of
# Hovorka's ten states as uninformed by a glucose sensor; their error
# CANNOT rise with sensor noise because they never use the sensor. An
# aggregate monotonicity test would therefore be dominated by states that
# are constant in the swept variable -- the same error 3.1 found in its own
# specification.
using InsulinGlucoseControl, LinearAlgebra, Random, Statistics
const IGC = InsulinGlucoseControl
say(x) = (println(stdout, x); flush(stdout))

struct HoldController{M<:AbstractModel} <: AbstractController
    model::M; u::Float64; obs::Symbol
end
struct HoldControllerState end
IGC.initial_state(::HoldController) = HoldControllerState()
IGC.controller_observable(c::HoldController) = c.obs
IGC.step_control(c::HoldController, st::HoldControllerState, ::Any, x, x̂, y, ctx) = (c.u, st)

m = baked_hovorka(); scen = scenario(:single_meal); r = resolve(scen, m)
act = ActuatorModel(m, [ChannelActuatorConfig(first(control_input_names(m)))])
NOISES = (0.01, 0.05, 0.1, 0.3, 0.6, 1.0)

function rmse_at(mk_est, sd)
    sen = SensorModel(m, [StateSensorConfig(glucose_observable(m), scen.dt;
                           noise_model = GaussianNoise(sd))])
    Q = scaled_covariance(m, 0.01)
    R = Matrix(max(sd,1e-6)^2 * I, length(sensed_names(sen)), length(sensed_names(sen)))
    est = mk_est(sen, Q, R)
    hc  = HoldController(m, equilibrium_basal(m), glucose_observable(m))
    tr = simulate(m, hc, HoldControllerState(), sen, act, est,
                  initial_state(est, copy(r.x0), scaled_covariance(m, 0.1)),
                  r.patient, r.profile, scen.tspan, scen.dt;
                  rng = MersenneTwister(scen.seed), label = "t33")
    return state_rmse(tr)
end

for (en, mk) in (("EKF", (s,Q,R) -> EKFConfig(m,s,Q,R)),
                 ("UKF", (s,Q,R) -> UKFConfig(m,s,Q,R)))
    say("\n=== $en  (Q1 = observed; x3 = uninformed control) ===")
    q1 = Float64[]; x3 = Float64[]
    for sd in NOISES
        try
            d = rmse_at(mk, sd)
            push!(q1, d[:Q1]); push!(x3, d[:x3])
            say("  noise $(rpad(sd,5)) Q1=$(rpad(round(d[:Q1];sigdigits=4),10)) x3=$(round(d[:x3];sigdigits=4))")
        catch e
            say("  noise $sd SKIP: " * first(sprint(showerror,e), 70)); break
        end
    end
    if length(q1) == length(NOISES)
        mono = all(q1[i] <= q1[i+1] * 1.02 for i in 1:length(q1)-1)
        say("  Q1 monotone in sensor noise: $mono   (rose $(round(q1[end]/q1[1]; sigdigits=4))x over the sweep)")
        say("  x3 rose $(round(x3[end]/x3[1]; sigdigits=4))x  -- expected ~1x if uninformed")
    end
end
say("\n3.3 DONE")
