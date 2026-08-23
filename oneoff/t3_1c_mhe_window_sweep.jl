# Is MHE's WINDOW the other half of O10? 5 steps at dt=5 is 25 min, against
# tmaxI = 55 min and 1/ka1 = 166 min. Sweep the window, identity arrival
# weight (the default) vs scaled, and watch the states that blew up.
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

m = baked_hovorka(); scen = scenario(:single_meal)
hold(mm, s) = HoldController(mm, equilibrium_basal(mm), glucose_observable(mm))

function rmse_for(mk, rv = 0.01)
    _, tr = IGC.filter_nees(mk, m, scen; r_variance = rv, build_controller = hold,
                            build_controller_state = c -> HoldControllerState())
    state_rmse(tr)
end

prior = rmse_for((mm,s,Q,R) -> EKFConfig(mm,s,Q,R), 1e10)
say("open-loop prior:  x1=$(round(prior[:x1];sigdigits=4))  x2=$(round(prior[:x2];sigdigits=4))  x3=$(round(prior[:x3];sigdigits=4))\n")
say("MHE window sweep (dt = $(scen.dt) min), IDENTITY arrival weight (the default):")
for w in (5, 12, 24, 36)
    try
        d = rmse_for((mm,s,Q,R) -> MHEConfig(mm,s,Q,R,w))
        say("  window $(rpad(w,3)) = $(rpad(Int(w*scen.dt),4)) min  x1=$(rpad(round(d[:x1];sigdigits=4),9)) " *
            "x2=$(rpad(round(d[:x2];sigdigits=4),9)) x3=$(rpad(round(d[:x3];sigdigits=4),9)) " *
            "Q1=$(round(d[:Q1];sigdigits=4))")
    catch e
        say("  window $w SKIP: " * first(sprint(showerror,e), 70))
    end
end
say("\nSame sweep with SCALED arrival weight inv(scaled_covariance(m, 0.1)):")
for w in (5, 12, 24, 36)
    try
        d = rmse_for((mm,s,Q,R) -> MHEConfig(mm,s,Q,R,w; arrival_weight = inv(scaled_covariance(mm, 0.1))))
        say("  window $(rpad(w,3)) = $(rpad(Int(w*scen.dt),4)) min  x1=$(rpad(round(d[:x1];sigdigits=4),9)) " *
            "x2=$(rpad(round(d[:x2];sigdigits=4),9)) x3=$(rpad(round(d[:x3];sigdigits=4),9)) " *
            "Q1=$(round(d[:Q1];sigdigits=4))")
    catch e
        say("  window $w SKIP: " * first(sprint(showerror,e), 70))
    end
end
say("\nMHE WINDOW DONE")
