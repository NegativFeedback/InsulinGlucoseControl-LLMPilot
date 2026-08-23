# Is UVA/Padova's negative Gp caused by a CONTROLLER, or by the MODEL?
# Open loop at basal, meal vs no meal. No controller decisions involved.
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

m    = baked_uva_padova()
scen = scenario(:single_meal)
r    = resolve(scen, m)
names = state_names(m)
say("states: $names")
say("equilibrium basal = $(round(equilibrium_basal(m); sigdigits=6))")
say("x0 = $(round.(r.x0; sigdigits=5))")

function run_case(label, profile, u)
    sen = SensorModel(m, [StateSensorConfig(glucose_observable(m), scen.dt)])
    act = ActuatorModel(m, [ChannelActuatorConfig(first(control_input_names(m)))])
    Q = scaled_covariance(m, 0.01)
    R = Matrix(0.01*I, length(sensed_names(sen)), length(sensed_names(sen)))
    est = EKFConfig(m, sen, Q, R)
    hc  = HoldController(m, u, glucose_observable(m))
    tr = simulate(m, hc, HoldControllerState(), sen, act, est,
                  initial_state(est, copy(r.x0), scaled_covariance(m, 0.1)),
                  r.patient, profile, scen.tspan, scen.dt;
                  rng = MersenneTwister(scen.seed), label = label)
    say("\n--- $label (u = $(round(u; sigdigits=5))) ---")
    for (i, s) in enumerate(names)
        v = @view tr.x[i, :]
        mn, mx = minimum(v), maximum(v)
        neg = mn < 0 ? "  <== NEGATIVE at t=$(tr.t[argmin(v)])" : ""
        say("  $(rpad(string(s),6)) min=$(rpad(round(mn;sigdigits=5),12)) max=$(round(mx;sigdigits=5))$neg")
    end
end

empty_profile = DisturbanceProfile(Float64[], Float64[])
run_case("basal + meal",    r.profile,     equilibrium_basal(m))
run_case("basal, NO meal",  empty_profile, equilibrium_basal(m))
run_case("ZERO insulin + meal", r.profile,  0.0)
say("\nUVA DIAG DONE")
