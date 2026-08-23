# Does ACTUATOR ERROR give the estimator something to do?
# Sensor noise does not make the open-loop prior diverge; actuator error
# does -- the estimator propagates the COMMANDED input while the plant
# receives a different one. That is an unmodelled input perturbation, the
# closest thing available to process noise without changing the plant.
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
say("equilibrium basal = $(round(equilibrium_basal(m); sigdigits=5)) mU/min")

function run(mk_est, rv, quantum)
    sen = SensorModel(m, [StateSensorConfig(glucose_observable(m), scen.dt;
                           noise_model = GaussianNoise(0.1))])
    ch  = quantum <= 0 ? ChannelActuatorConfig(first(control_input_names(m))) :
          ChannelActuatorConfig(first(control_input_names(m));
                                delivery_fn = QuantizedDelivery(quantum))
    act = ActuatorModel(m, [ch])
    Q = scaled_covariance(m, 0.01)
    R = Matrix(rv * I, length(sensed_names(sen)), length(sensed_names(sen)))
    est = mk_est(sen, Q, R)
    hc  = HoldController(m, equilibrium_basal(m), glucose_observable(m))
    tr = simulate(m, hc, HoldControllerState(), sen, act, est,
                  initial_state(est, copy(r.x0), scaled_covariance(m, 0.1)),
                  r.patient, r.profile, scen.tspan, scen.dt;
                  rng = MersenneTwister(scen.seed), label = "act")
    return mean(aggregate_error(tr)), state_rmse(tr)
end

ekf = (s,Q,R) -> EKFConfig(m,s,Q,R)
mhe = (s,Q,R) -> MHEConfig(m,s,Q,R,24; arrival_weight = inv(scaled_covariance(m, 0.1)))

for (qn, q) in (("ideal actuator", 0.0), ("quantum 2.0 mU/min", 2.0), ("quantum 5.0 mU/min", 5.0))
    say("\n=== $qn ===")
    for (en, mk) in (("EKF", ekf), ("MHE(24,scaled)", mhe))
        try
            f, fd = run(mk, 0.01, q)
            p, pd = run(mk, 1e10, q)
            say("  $(rpad(en,15)) filter=$(rpad(round(f;sigdigits=5),9)) prior=$(rpad(round(p;sigdigits=5),9)) " *
                "ratio=$(rpad(round(f/p;sigdigits=4),8)) Q1 $(round(fd[:Q1];sigdigits=3))/$(round(pd[:Q1];sigdigits=3))")
        catch e
            say("  $(rpad(en,15)) SKIP: " * first(sprint(showerror,e), 75))
        end
    end
end
say("\nACTUATOR DONE")
