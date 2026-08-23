# one-off 3.1 — does each estimator actually USE its measurements?
#
# An estimator that ignores its measurements entirely passes every test in
# the current suite: it runs, returns the right shape, and produces a
# plausible trajectory. The only way to see it is to compare against the
# same filter with its measurement update disabled.
#
# METHOD. The controller is held CONSTANT (basal), so the plant trajectory
# is bit-identical across runs and the estimator is the only variable.
# The open-loop prior is the same filter with R enormous: the gain goes to
# ~0, so it propagates x̂0 through the dynamics and never corrects. That is
# "propagate the initial state with no measurements", implemented through
# the real code path rather than a reimplementation of it.
using InsulinGlucoseControl, LinearAlgebra, Random, Statistics
say(x) = (println(stdout, x); flush(stdout))

struct HoldController{M<:AbstractModel} <: AbstractController
    model::M; u::Float64; obs::Symbol
end
struct HoldControllerState end
InsulinGlucoseControl.initial_state(::HoldController) = HoldControllerState()
InsulinGlucoseControl.controller_observable(c::HoldController) = c.obs
InsulinGlucoseControl.step_control(c::HoldController, st::HoldControllerState,
    ::Any, x, x̂, y, ctx) = (c.u, st)

const SCEN = scenario(:single_meal)

function run_pair(name, build_est, model)
    hold(m, s) = HoldController(m, equilibrium_basal(m), glucose_observable(m))
    res = Dict{Symbol,Any}()
    for (tag, rv) in ((:filter, 0.01), (:prior, 1e10))
        try
            _, tr = InsulinGlucoseControl.filter_nees(build_est, model, SCEN;
                        r_variance = rv, build_controller = hold,
                        build_controller_state = c -> HoldControllerState())
            res[tag] = mean(aggregate_error(tr))
            res[Symbol(tag, :_per)] = state_rmse(tr)
        catch err
            res[tag] = NaN
            res[Symbol(tag, :_err)] = first(sprint(showerror, err), 100)
        end
    end
    f = get(res, :filter, NaN); p = get(res, :prior, NaN)
    ratio = f / p
    verdict = isnan(f) || isnan(p) ? "SKIP" :
              ratio < 0.9  ? "USES MEASUREMENTS" :
              ratio < 1.0  ? "marginal" : "IGNORES MEASUREMENTS"
    say("  $(rpad(name, 10)) filter=$(round(f;sigdigits=5))  prior=$(round(p;sigdigits=5))  " *
        "ratio=$(round(ratio;sigdigits=4))  $verdict")
    # PER-STATE, because an aggregate over states that glucose cannot
    # observe dilutes a filter that works. If the observed state improves
    # sharply while the rest do not, the filter is fine and the aggregate
    # is the wrong summary.
    if haskey(res, :filter_per) && haskey(res, :prior_per)
        fp, pp = res[:filter_per], res[:prior_per]
        for k in sort(collect(keys(fp)); by = string)
            f2, p2 = fp[k], pp[k]
            r2 = f2 / p2
            mark = r2 < 0.5 ? "  <== strongly informed" : (r2 > 1.5 ? "  <== WORSE" : "")
            say("        $(rpad(string(k),6)) filter=$(round(f2;sigdigits=4))  prior=$(round(p2;sigdigits=4))  ratio=$(round(r2;sigdigits=4))$mark")
        end
    end
    haskey(res, :filter_err) && say("      filter err: $(res[:filter_err])")
    haskey(res, :prior_err)  && say("      prior  err: $(res[:prior_err])")
end

builders = [
    ("EKF",  (m,s,Q,R) -> EKFConfig(m,s,Q,R)),
    ("UKF",  (m,s,Q,R) -> UKFConfig(m,s,Q,R)),
    ("MHE",  (m,s,Q,R) -> MHEConfig(m,s,Q,R,5)),
    # DIAGNOSIS TEST: same MHE, arrival weight scaled to the model instead
    # of the identity default. If this alone fixes the blow-up, the defect
    # is the isotropic default, not the MHE implementation.
    ("MHE-scal", (m,s,Q,R) -> MHEConfig(m,s,Q,R,5;
        arrival_weight = inv(scaled_covariance(m, 0.1)))),
]
for (mn, model) in (("hovorka", baked_hovorka()),)
    say("\n=== $mn ===")
    for (en, b) in builders
        run_pair(en, b, model)
    end
end
say("\n3.1 DONE")
