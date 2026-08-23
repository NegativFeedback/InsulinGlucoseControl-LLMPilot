# §1.1 (P0) — every declared disturbance channel perturbs the trajectory.
#
# The test whose absence let a literal `:D_g` drop every meal for two of
# three models while 4232 tests passed. Two claims:
#   (a) a meal MOVES glucose  — max|Δ| > 0
#   (b) bigger meal, bigger move — monotone in meal size
# (b) matters independently: a channel could be connected through a
# saturating or sign-flipped path and still satisfy (a).
using InsulinGlucoseControl, Random, Printf, Statistics

MODELS = [(:hovorka, baked_hovorka((BW=70.0,))), (:bergman, baked_bergman()),
          (:uva_padova, baked_uva_padova())]

struct HoldController{M<:AbstractModel} <: AbstractController
    model::M; u::Float64; obs::Symbol
end
struct HoldState end
InsulinGlucoseControl.initial_state(::HoldController) = HoldState()
InsulinGlucoseControl.controller_observable(c::HoldController) = c.obs
InsulinGlucoseControl.step_control(c::HoldController, s::HoldState, ::Any, x, x̂, y, ctx) =
    (c.u, s)

fail = 0
# DESIGN-ONLY MODELS CANNOT BE A PLANT, so the closed-loop form of this
# test does not apply to them — `simulate` refuses Bergman by design. The
# claim still must be checked for those models, one level down: does the
# declared disturbance channel move the RHS at all? A design model whose
# meal channel is disconnected would silently give any controller built on
# it a meal-blind internal predictor.
for (mk, m) in MODELS
    if !is_simulator_capable(m)
        chans = disturbance_input_names(m)
        nm0 = state_names(m)
        x = [Float64(FASTING_STATE_MMOL[s]) for s in nm0]
        u = [equilibrium_basal(m)]
        d0 = zeros(length(chans))
        f0 = continuous_rhs(m, x, u, d0, 0.0)
        okc, okm = true, true
        for j in eachindex(chans)
            devs = Float64[]
            for a in (meal_amount(m, 12.5), meal_amount(m, 50.0), meal_amount(m, 100.0))
                d = zeros(length(chans)); d[j] = a
                push!(devs, maximum(abs, continuous_rhs(m, x, u, d, 0.0) .- f0))
            end
            devs[1] > 0 || (okc = false)
            all(devs[i] < devs[i+1] for i in 1:2) || (okm = false)
            @printf("%-11s channel %-8s (design-only, RHS check)  moves: %-5s monotone: %-5s  %s\n",
                    mk, string(chans[j]), devs[1] > 0,
                    all(devs[i] < devs[i+1] for i in 1:2),
                    [round(v; sigdigits=3) for v in devs])
        end
        okc || (fail += 1); okm || (fail += 1)
        continue
    end
    nm = state_names(m)
    x0 = [Float64(FASTING_STATE_MMOL[s]) for s in nm]
    obs = glucose_observable(m)
    sen = SensorModel(m, [StateSensorConfig(obs, 5.0)])
    act = ActuatorModel(m, [ChannelActuatorConfig(first(control_input_names(m)))])
    basal = equilibrium_basal(m)
    chans = disturbance_input_names(m)
    run(amt) = begin
        c = HoldController(m, basal, obs); e = UKFConfig(m, sen)
        tr = simulate(m, c, initial_state(c), sen, act, e,
                      initial_state(e, copy(x0), scaled_covariance(m, 0.1)),
                      Patient(:t,(BW=70.0,),x0,:synthetic),
                      DisturbanceProfile(amt == 0 ? MealSignal[] : [MealSignal(amt, 60.0)]),
                      (0.0, 480.0), 5.0; rng = MersenneTwister(7),
                      patient_params_policy = :off)
        tr.y[obs]
    end
    base = run(0.0)
    # MEALS IN GRAMS, converted per model. Previously these were sizes in
    # each model's own channel units chosen to look similar (277 vs 50),
    # which made the same "meal" differ by ~1000x in delivered glucose --
    # the whole of O3. `meal_amount` is now the only place the factor
    # lives, so a gram is a gram on every model.
    grams = [12.5, 25.0, 50.0, 100.0]
    sizes = [meal_amount(m, g) for g in grams]
    devs = [maximum(abs, run(a) .- base) for a in sizes]
    mono = all(devs[i] < devs[i+1] for i in 1:length(devs)-1)
    ok_a = devs[1] > 0
    ok_a || (fail += 1); mono || (fail += 1)
    @printf("%-11s channels=%-10s  (a) moves: %-5s  (b) monotone: %-5s\n",
            mk, string(chans), ok_a, mono)
    # Report the excursion in mg/dL so the models are directly comparable.
    mgdl = [glucose_units(m) === :mmoll ? mmol_to_mgdl(d) : d for d in devs]
    @printf("            grams %s -> max|Δ| %s mg/dL\n", grams,
            [round(v; sigdigits=3) for v in mgdl])
end
println(fail == 0 ? "\nPASS — every disturbance channel reaches its plant, monotonically." :
                    "\nFAIL — $fail assertion(s) failed.")
