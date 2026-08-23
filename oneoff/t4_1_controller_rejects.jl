# one-off 4.1 — does every controller actually REJECT a disturbance?
#
# Compared against an OPEN LOOP HELD AT EQUILIBRIUM BASAL, not zero input:
# zero insulin is not a control policy, it is a different experiment, and
# beating it proves only that the controller delivers insulin at all. Basal
# is the honest baseline — the thing a patient would do without a
# controller.
#
# Same meal, same seed, same plant. The controller is the only variable.
using InsulinGlucoseControl, LinearAlgebra, Random
const IGC = InsulinGlucoseControl
say(x) = (println(stdout, x); flush(stdout))

struct HoldController{M<:AbstractModel} <: AbstractController
    model::M; u::Float64; obs::Symbol
end
struct HoldControllerState end
IGC.initial_state(::HoldController) = HoldControllerState()
IGC.controller_observable(c::HoldController) = c.obs
IGC.step_control(c::HoldController, st::HoldControllerState, ::Any, x, x̂, y, ctx) = (c.u, st)

function tir_of(model, ctrl, cst, scen, r)
    sen = SensorModel(model, [StateSensorConfig(glucose_observable(model), scen.dt;
                               noise_model = GaussianNoise(0.1))])
    act = ActuatorModel(model, [ChannelActuatorConfig(first(control_input_names(model)))])
    # EVERY run gets the SAME estimator, including the basal baseline, so
    # the controller stays the only variable. `simulate` refuses
    # `estimator === nothing` for anything but APIDController, and mixing
    # estimated and true state feedback across rows would compare two
    # different experiments.
    Q = scaled_covariance(model, 0.01)
    R = Matrix(0.01 * I, length(sensed_names(sen)), length(sensed_names(sen)))
    est = EKFConfig(model, sen, Q, R)
    P0 = scaled_covariance(model, 0.1)
    est_st = initial_state(est, copy(r.x0), P0)
    tr = simulate(model, ctrl, cst, sen, act, est, est_st,
                  r.patient, r.profile, scen.tspan, scen.dt;
                  rng = MersenneTwister(scen.seed), label = "t41")
    m = trace_metrics(tr)
    return get(m, :TIR, NaN)
end

scen = scenario(:single_meal)
for (mn, model) in (("hovorka", baked_hovorka()),
                    ("bergman", baked_bergman()),
                    ("uva_padova", baked_uva_padova()))
    r = resolve(scen, model)
    base = try
        hc = HoldController(model, equilibrium_basal(model), glucose_observable(model))
        tir_of(model, hc, HoldControllerState(), scen, r)
    catch e
        say("$mn BASELINE FAILED: " * first(sprint(showerror,e),90)); continue
    end
    say("\n=== $mn  (open-loop basal TIR = $(round(base; sigdigits=4))) ===")
    ctrls = [("NMPC",       () -> (NMPCController(model, 6, scen.dt, r.target), NMPCState(6))),
             ("APID",       () -> (c = APIDController(model, r.target, scen.dt); (c, initial_state(c)))),
             ("BasalBolus", () -> (c = BasalBolusController(model); (c, initial_state(c))))]
    for (cn, mk) in ctrls
        try
            c, cst = mk()
            t = tir_of(model, c, cst, scen, r)
            d = t - base
            verdict = d > 0.02 ? "REJECTS" : (d > -0.02 ? "NO EFFECT" : "WORSE THAN BASAL")
            say("  $(rpad(cn,11)) TIR=$(rpad(round(t;sigdigits=4),8)) Δ=$(rpad(round(d;sigdigits=3),9)) $verdict")
        catch e
            say("  $(rpad(cn,11)) SKIP: " * first(sprint(showerror,e), 85))
        end
    end
end
say("\n4.1 DONE")
