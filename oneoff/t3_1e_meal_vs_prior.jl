# Is the MEAL the unmodelled disturbance driving the prior's error?
# Same harness, x-hat-0 started AT truth with a matched model, so a
# near-zero prior error is the expectation. Fasting vs single_meal.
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

m = baked_hovorka()

function prior_err(scname; exact_x0 = true)
    scen = scenario(scname); r = resolve(scen, m)
    sen = SensorModel(m, [StateSensorConfig(glucose_observable(m), scen.dt;
                           noise_model = GaussianNoise(0.1))])
    act = ActuatorModel(m, [ChannelActuatorConfig(first(control_input_names(m)))])
    Q = scaled_covariance(m, 0.01)
    R = Matrix(1e10 * I, length(sensed_names(sen)), length(sensed_names(sen)))  # prior only
    est = EKFConfig(m, sen, Q, R)
    P0 = scaled_covariance(m, 0.1)
    x0 = exact_x0 ? copy(r.x0) :
         r.x0 .+ sqrt.(diag(P0)) .* randn(MersenneTwister(scen.seed + 1), length(r.x0))
    hc = HoldController(m, equilibrium_basal(m), glucose_observable(m))
    tr = simulate(m, hc, HoldControllerState(), sen, act, est,
                  initial_state(est, x0, P0), r.patient, r.profile,
                  scen.tspan, scen.dt; rng = MersenneTwister(scen.seed), label = "meal")
    d = state_rmse(tr)
    n_meals = length(r.profile.meals)
    return mean(aggregate_error(tr)), d, n_meals
end

say("PRIOR-ONLY (R = 1e10), estimate started AT truth, matched model.")
say("If the model is perfect and nothing is unmodelled, this should be ~0.\n")
for sc in (:fasting, :single_meal)
    try
        e, d, nm = prior_err(sc)
        say("  $(rpad(string(sc),13)) meals=$(rpad(nm,3)) prior_err=$(rpad(round(e;sigdigits=5),9)) " *
            "Q1=$(rpad(round(d[:Q1];sigdigits=3),8)) G1=$(rpad(round(d[:G1];sigdigits=3),8)) x3=$(round(d[:x3];sigdigits=3))")
    catch err
        say("  $(rpad(string(sc),13)) SKIP: " * first(sprint(showerror,err), 80))
    end
end
say("\nSame, but estimate drawn from N(x0, P0) as filter_nees does:")
for sc in (:fasting, :single_meal)
    try
        e, d, nm = prior_err(sc; exact_x0 = false)
        say("  $(rpad(string(sc),13)) meals=$(rpad(nm,3)) prior_err=$(round(e;sigdigits=5))")
    catch err
        say("  $(rpad(string(sc),13)) SKIP: " * first(sprint(showerror,err), 80))
    end
end
say("\nMEAL CHECK DONE")
