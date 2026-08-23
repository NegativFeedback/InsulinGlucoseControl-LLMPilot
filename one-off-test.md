# One-off investigative tests

Proposals for **one-shot investigations**, not permanent suite additions.
Each asks a question the regression suite structurally cannot: the suite
checks that code *runs and returns the shape it promised*, and nearly every
defect found in this project instead had the code run fine and return a
plausible number that was wrong.

## Why this list exists

On 2026-08-12 the suite passed **4232 tests** while two of three models had
been running with **no meal disturbance at all**. `backbone.jl` matched the
meal channel against a literal `:D_g`; Hovorka's channel is `:D_g`, so it
worked, while Bergman's `:D_g_b` and UVA/Padova's `:D_g_u` silently
evaluated to `0.0`. Trajectories were bit-identical with and without a
meal — `max|Δ| = 0.0000` — and nothing errored.

Every guard passed because each was true: the profile constructed, the
simulation ran, the trace had the right length, metrics computed. **No test
asked whether a disturbance disturbs anything.**

That is the shape of every serious defect here: `:G_t` as a package-wide
observable, `3.9/10.0` as a package-wide band, `13.368 mU/min` into a
pmol/kg/min channel, `FASTING_STATE_MMOL` keyed on wrong state names,
`check_units` returning `true` unconditionally. None threw. Each produced
numbers that looked like physics.

**The organising principle below: assert that an input CHANGES an output,
and that the change has the right sign, magnitude and units.** A test that
only checks a call succeeds cannot catch a disconnected wire.

---

## SCOPE, 2026-08-16

**UVA/Padova is OUT OF SCOPE and will be re-coded by hand during the
rewrite.** O12 and O13 stand as the record of what was found and why, but
they are not work items here. **Hovorka is the definitive model** until the
rewrite; Bergman remains in scope as a design model. Any result below
measured on UVA/Padova should be read as history, not as a live claim —
in particular §4.1's UVA/Padova rows and §2.2's cross-model basal
agreement, both of which rest on a model now known to have a defective
insulin-action equation.

## OPEN PROBLEMS — found, not yet resolved

Live defects and unresolved questions surfaced while writing this list.
Each names what is known, what is not, and what would settle it. Dated so
staleness is visible.

**O1 — The UKF cannot be made consistent by tuning Q. (2026-08-15, OPEN)**
`calibrate_process_noise` bisects `q_scale` over (0, 1) to drive NEES to 1
and now returns `converged = false` with NEES **0.229 at the bracket
floor** (q = 1e-4). NEES falls as Q rises, so no Q in the bracket reaches
consistency: the filter is over-conservative in steady state — its
covariance does not shrink as fast as its error does.

Exposed, not caused, by O2. Previously `filter_nees` initialised the
estimator at the EXACT true state while telling it P₀ = 10% uncertainty,
which is not a consistency test at all: NEES measures error against claimed
covariance, and zero initial error makes it zero by construction. It went
unnoticed because the old non-equilibrium fasting state made the plant
diverge immediately and manufacture the error the calibration relied on.
Initialisation is now `x̂₀ ~ N(x₀, P₀)`, which is what P₀ asserts and what a
deployed filter faces — and the test still fails, correctly.

*To settle:* decide whether to widen the bracket, calibrate P₀ jointly with
Q, or record that this filter is not Q-tunable to consistency. Do NOT
adjust the harness further until that is decided — chasing green here means
tuning production code to a test.

**O2 — The tuning matrix is invalid on two counts. (2026-08-15, OPEN)**
Every entry in `tuned_values.jl` predates both fixes:

  * meals never reached Bergman or UVA/Padova (literal `:D_g` in
    `backbone.jl`), so their rows were optimised against a scenario with no
    disturbance;
  * every model now starts from a different initial condition.

*To settle:* one re-run of `scripts/tune_matrix.jl` AFTER O1 is decided —
otherwise it needs doing twice.

**O3 — Meal magnitude is not commensurate across models. (2026-08-15,
RESOLVED)** Fixed by declaring `meal_units` per model and converting at the
interface. A 50 g meal now produces **187 mg/dL** on Hovorka and **152
mg/dL** on UVA/Padova — a **1.23x** spread, down from ~1270x. The residual
is genuine physiology (distribution volume, absorption), not units.
`meal_amount(model, grams)` is the single conversion point; `resolve` also
converts standard-scenario meals, which were 180x too small on both mg/dL
models. Original finding: A 277-unit Hovorka meal moves glucose 10.4 mmol/L
(= 187 mg/dL); a 50-unit UVA/Padova meal moves it **0.147 mg/dL**. That is
**~1270x** apart in physiological effect. Both are exactly linear in meal
size, so this is a scale factor and not a saturation artefact. `profile_for` picks 277 vs 50 by
glucose units, which is a proxy for nothing. Same shape as the insulin
gap: a per-model input scale that is undeclared. See §1.3.

*To settle:* express meals in grams and convert per model, as insulin now
is; or declare a per-model meal unit in `ModelSpec`.

**O4 — Bergman's fasting state is not an exact equilibrium. (2026-08-15,
ACCEPTED)** Residual 2.5e-03 against 1.6e-09 and 2.0e-10 for the other two.
The minimal model folds basal into `Ib` and admits no exact equilibrium at
this glucose with zero exogenous insulin. Believed structural. Pinned with
a looser tolerance so a future tightening is deliberate; revisit only if
Bergman results look biased at t = 0.

**O5 — 37 unverified dimensional claims. (2026-08-12, OPEN)** See §2.3.
`check_units` returns `true` unconditionally in MTK 11.37.1 and Hovorka's
annotations are Unitful, which MTK no longer depends on. Nothing has ever
checked them.

**O6 — UVA/Padova insulin sensitivity. (2026-08-12, OPEN — and §1.2 now
points the other way)** §1.2 measured Hovorka as ~3.7x MORE responsive per
unit of its own equilibrium basal than UVA/Padova, which contradicts the
"UVA/Padova is hypersensitive" reading. See §5.3. A
physiologically-sensible basal scores 58.11 where Hovorka at the same ratio
scores 7.44. Note this measurement predates the meal and fasting fixes and
should be re-taken before being reasoned from.

**O8 — Designed probes do not improve state estimation on Hovorka.
(2026-08-15, OPEN — measured)** The `signal_design.jl` criterion predicted
a 7x reduction in `x3` RMSE; a paired 12-seed closed-loop check measured
**0.004%** (0.0048759 -> 0.0048757). Diagnosis:

    delivered u differs by      4.80
    true state x differs by    79.03
    estimate  x differs by     79.03   <- identical
    estimation error differs by 9.5e-07

The probe moves truth and estimate together. When the input is KNOWN to the
estimator, the error dynamics `e' = (A - KC)e` do not contain `u`, so a
probe cancels out of the error to first order. Gain can come only from
NONLINEARITY — `u` steering the trajectory to where `A(x)` differs — which
is second order and small near an operating point over 2 h.

This is structural, not a defect in the implementation, and it bounds what
the whole dual-control-for-state-estimation contribution can deliver. It
does NOT say the idea is wrong; it says the payoff must be demonstrated
where the nonlinearity is exercised (long horizons, large excursions,
post-meal transients) rather than assumed from a Gramian.

Separately it exposed a real bug, now fixed: `design_probe` scored probes
against ZERO insulin rather than basal, contradicting its own comment, so
most of the reported "54x" was the information in the step from basal to
zero.

*To settle:* re-run the comparison over a post-meal horizon and a long
window, on UVA/Padova as well as Hovorka, before any thesis claim rests on
probe-derived estimation gain. Control cost was measured as nil in the same
run (TIR 0.617 -> 0.673, i.e. the probe's extra insulin happened to help),
so the tradeoff is currently unmeasured in the direction that matters.

**O11 — THE PLANT HAS NO PROCESS NOISE, so there is barely an estimation
problem to solve. (2026-08-16, OPEN — structural, bears on the thesis
premise)**

`simulate()` takes no process-noise argument: the plant is a deterministic
ODE integration. The package models three OTHER uncertainty categories —
sensor noise (`GaussianNoise`/`ColoredNoise`), infusion quantisation, and
plant-vs-design mismatch — but nothing perturbs the state dynamics
themselves. The `filter_nees` harness that every estimator result below was
measured through additionally runs `plant = model`, so there is no
structural mismatch either.

*Consequence.* With matched dynamics, known inputs, and a STABLE plant, the
initial-condition error decays on its own. Open-loop prediction converges
to truth unaided, and a filter can only speed that up in the directions the
sensor observes. The estimation problem is close to degenerate.

*This explains, in one stroke, results previously read as separate:*

    3.1  EKF/UKF beat an open-loop prior by only 3%
         -> the prior is near-optimal; expected, not a defect
    3.1  x1,x2,x3 flat at ratio 1.00
         -> nothing drives them away from prediction, so nothing to correct
    3.1b tuner converges to a LARGE arrival weight regardless of weighting
         -> trusting the model IS estimation-optimal on a noiseless plant
    3.1b every tuned config ~24% worse for control
         -> estimation-optimal and control-optimal diverge when estimation
            is trivially solved

*Bearing on O8, and this is the important part.* The dual-control
contribution is probing to improve STATE estimation. On a plant with no
process noise, a matched model and a stable equilibrium, there is almost no
persistent state uncertainty for a probe to reduce — which is a stronger
and simpler explanation for the measured 0.004% than the nonlinearity
argument O8 currently rests on. **The 7x-predicted / 0.004%-measured gap
should be re-examined with process noise present before any thesis claim
rests on either explanation.**

**O11 UPDATE (2026-08-16): actuator error is NOT a substitute, and the
MEAL may already be the missing disturbance.**
(`oneoff/t3_1d_actuator_error.jl`) Tested whether actuator error can play
the role of process noise — it perturbs the trajectory in a way the
estimator's model does not know, which is the right shape. It does not:

    quantum        prior aggregate error
    ideal                 0.54284
    2.0 mU/min            0.54288
    5.0 mU/min            0.54286

Unchanged to the fourth decimal across an 85% granularity change against a
5.848 mU/min basal. `QuantizedDelivery` rounds DOWN deterministically, so
it is a consistent BIAS rather than a stochastic perturbation, and a bias
in a stable system produces an offset the prior tracks as well as the
filter does. **Actuator quantisation does not substitute for process
noise; the rewrite still needs the real thing.**

**RETRACTED 2026-08-16, same day, by measurement.**
(`oneoff/t3_1e_meal_vs_prior.jl`) The paragraph below inferred that the
MEAL was the unmodelled disturbance driving the prior's 0.54 error. It is
not. Prior-only, estimate started at truth:

    scenario      meals   prior error
    fasting         0       0.5428
    single_meal     1       0.54284

Identical to five digits. The meal contributes nothing. Drawing
`x̂₀ ~ N(x₀, P₀)` instead gives 0.40608 and 0.39949 — also indistinguishable.

**What actually dominates is `x3`.** Per state, with a matched model and
the estimate started AT the truth, where every error should be zero:

    x3 = 0.478      <- 88% of the 0.54 aggregate
    Q1 = 0.0126
    G1 = 1.65e-13   <- the meal-driven gut compartment is EXACT

`G1` at 1e-13 proves the estimator knows the meal. So the residual is
specific to `x3`, the insulin action state, and persists with zero initial
error and no model mismatch. The natural suspect is the INSULIN INPUT the
estimator propagates versus what the plant receives — the same class as
the `:D_g` meal-channel defect, on the insulin path into the estimator
rather than the disturbance path into the plant. **Not established; this
is one measurement and the next step is to compare the `u` the estimator
integrates against `trace.u_actual` directly.**

*It also re-opens O11 rather than settling it.* The prior's error is NOT
near-zero even at fasting with a perfect initial estimate, so "there is
nothing to estimate" was too strong — but the reason is a suspected input
defect, not process noise. Both questions stand separately.

*The original inference, retained so the error is visible.* This harness
initialised `x̂₀` AT the true `x₀`
with a matched model, which should give a near-zero prior error. It gives
**0.54**. So an unmodelled disturbance already dominates, and the only
candidate is **the meal** — the estimator is not told about it. If that is
right, O11 overstates the case: there IS already something for a filter to
estimate on a meal scenario, and §3.1's "the prior is near-optimal" holds
for the FASTING case rather than universally.

*Not established, and the harness has a known flaw.* `filter_nees`
deliberately draws `x̂₀ ~ N(x₀, P₀)`; this run did not, so its absolute
numbers are not comparable to §3.1's. And MHE's ratio improving with
coarser quantisation (1.305 -> 1.159 -> 1.025, filter error falling while
the prior stays flat) is unexplained.

*To settle:* re-run §3.1 on the FASTING scenario, where there is no meal,
and compare against the single_meal numbers. If the filter/prior gap is
larger with a meal, the meal is the disturbance doing the work and O11
should be narrowed accordingly.

*To settle (original):* add a process-noise term to the plant integration — the
natural form is `dx = f(x,u,d)dt + G dW` with a per-state diffusion scaled
like `scaled_covariance`, so it composes with the existing per-model state
scales. That is a change to the SIMULATION ARCHITECTURE and therefore a
decision, not a fix: it changes every stored result, invalidates the tuning
matrix again (O2), and makes NEES (O1) meaningful in a way it currently is
not. Recorded rather than implemented.

**O12 — UVA/Padova does not hold at equilibrium under its OWN
`equilibrium_basal`. (2026-08-16, OPEN — measured; reframes O6)**
(`oneoff/t4_1c_uva_openloop.jl`)

Open loop, constant input, NO controller and NO meal, started from the
model's own fasting state with `u = equilibrium_basal(m) = 0.44083`:

    Gp     186.31 -> 141.1     -24%
    X_u     13.36 -> 44.612    3.3x
    Isc2    6.4162 -> 21.66    3.4x
    Isc1    7.1204 -> 24.197   3.4x

Glucose falls by a quarter and every insulin state triples. That is what
delivering TOO MUCH insulin looks like. The equilibrium finder reports a
residual of 2.0e-10 for this model, so the finder and the simulation
disagree about what holds this plant steady.

*This reframes O6.* §2.2 measured `default_therapy(uva).basal_rate` =
0.0202 against `equilibrium_basal` = 0.4408 and read the 21.8x gap as a
defect in `default_therapy`. This measurement points the other way:
0.44083 demonstrably drives glucose DOWN, and 0.0202 is in the direction
that would hold it. **Establish which of the two is right before either is
used as a reference**, and note §2.2's cross-model agreement result (1.14x
Hovorka vs UVA/Padova) rests on the suspect number.

*It also clears one hypothesis.* No state goes negative in ANY open-loop
case — basal+meal, basal+no-meal, or zero-insulin+meal. `Gp` stays within
141..461. So §4.1's `Gp = -2.6192` is CONTROLLER-DRIVEN, not a spontaneous
model divergence. The model is not unstable on its own; it is being driven
there. That is consistent with a controller acting on a plant whose basal
reference is ~22x too high.

*To settle:* integrate from `x0` with a bisection on constant `u` and find
the rate that actually gives `dGp/dt = 0`, then compare against both
`equilibrium_basal` and `default_therapy`. One simulation per candidate;
no controller involved.

**O13 — UVA/Padova's insulin-action equation is MISSING THE BASAL
SUBTRACTION. (2026-08-16, OPEN — static review + measurement agree; likely
the root cause of O12 and of 4.1's UVA/Padova rows)**

`src/models/uva_padova.jl:157`

    D(X_u) ~ -k_p * X_u + k_p * I_u

Dalla Man (2007) is

    dX/dt = -p_2U * X + p_2U * (I - I_b),   X(0) = 0

driven by the DEVIATION of plasma insulin from basal, so insulin action is
zero at basal by construction. **There is no `I_b` parameter anywhere in
this file.** As written, `X_u` relaxes toward `I_u` rather than toward
zero, and the fasting state shows exactly that: `X_u = I_1 = I_d = 13.36`,
all equal, because `X_u` tracks plasma insulin instead of sitting at 0.

*Quantified.* Insulin-dependent utilisation is
`(V_m0 + V_mx * X_u) * Gt / (K_m0 + Gt)` with `V_m0 = 2.50`,
`V_mx = 0.047`:

    X_u        utilisation        vs intended
    0    (correct)   2.500        --
    13.36 (fasting)  3.128        +25%
    44.61 (peak)     4.597        +84%

Glucose is consumed 25% too fast at rest and up to 84% too fast under
basal insulin. The measured open-loop drift is a 24% fall in `Gp` over the
no-meal run (O12), which this accounts for directly.

*What it explains.* O12's failure to hold at equilibrium; §4.1's every
controller worse than basal on this model; `Gp` driven negative once a
controller adds insulin on top of an already over-utilising plant; and the
long-standing impression that this model's plots look wrong.

*What it does NOT explain.* The equilibrium finder reports residual 2.0e-10
on this model. If the equations are as written, the finder is solving them
correctly and the fault is upstream in the model, not in the finder — but
that should be confirmed rather than assumed.

*A second, smaller thing found in the same review.* Line 151,
`D(Il) ~ -(m_1 + 0.0) * Il + m_2 * Ip_u` — the literal `0.0` occupies the
slot where Dalla Man has `m_3`, the hepatic extraction term. That may be a
deliberate simplification consistent with the `:approximate` tier, but it
is written as arithmetic rather than declared, so nothing records the
choice or its consequence.

*This is model physics and therefore a decision, not a fix.* Adding `I_b`
changes every UVA/Padova result on record, re-invalidates its tuning rows
(O2), and moves the model's fidelity tier. Recorded, not implemented.

**O9 — `patient_merge_det` hangs inside Supposition's `@check`.
(2026-08-16, OPEN — property disabled, invariant preserved elsewhere)**

Established by bisection rather than inference:

  * The other three properties in `test_supposition.jl` pass in **25s**
    total, so the file is not at fault.
  * The property body run DIRECTLY is fast and passes — **0.05s per case**
    after warm-up, `deterministic = true` at bw = 50, 70 and 120.
  * With **`max_examples = 1`** it still hangs past 300s. So it is neither
    shrinking nor example count: a single invocation costing 0.05s
    standalone does not terminate inside `@check`.

**CORRECTION (2026-08-16, `727618c`).** The third bullet's inference is
wrong, and it sent the investigation the wrong way. **`max_examples` caps
GENERATION, not the shrink search.** A property that fails on its first
and only generated example still enters shrinking, and that search is
unbounded — so "hangs at `max_examples = 1`" is evidence *for* shrinking,
not against it. O9 should be re-examined under that reading.

The same mechanism was measured directly in `trapz_property`, which was
the true cause of the suite swinging 7m34s ↔ >25m — not `patient_merge_det`,
and not any of the three explanations offered along the way (cumulative
growth, concurrent load, the `972ecee` budget guard; all three wrong).
`Data.Floats{Float64}(; minimum, maximum)` still emits **NaN** — bounds
constrain magnitude, not NaN-ness — and `isapprox(NaN, NaN)` is `false`,
so the property failed where the code was correct, then shrank forever.
Over 3000 draws run directly: **13 failures, all NaN artefacts, zero real
mismatches.**

Two lessons that outlive this file:

  * A timed-out Julia run **flushes no summary**, so an unbounded shrink
    converts a whole-suite verdict into silence (`EXIT=124`, zero
    `Test Failed` lines). Suite-level timing claims made from such runs
    are worthless.
  * `test/SuppositionDB` is **gitignored mutable state** that replays past
    counterexamples. Identical checkouts did different work while
    `git status` stayed clean. Any property framework in the rewrite wants
    this off or tracked.

This was the second of the two causes of the suite blowing out from ~8 min
to >50 min (the first was `a non-converging filter`, 25m58s, since fixed to
6.7s). It also wasted an investigation, because the plausible story —
"Supposition shrinks on failure, and this property simulates, so a
regression amplifies ~100x" — was wrong, and I pursued it before testing
it.

A cooperative deadline cannot rescue this. `check_deadline` fires BETWEEN
attempts and the hang is WITHIN one, and Julia cannot reliably interrupt a
running computation from outside it.

*Not deleted, skipped:* the invariant is worth having, and merge
determinism is meanwhile asserted directly in `test_baked_equivalence.jl`
without going through Supposition.

*To settle:* find why one `@check` invocation of a 0.05s body does not
return. Candidates in order — Supposition running the body inside a Task
that interacts badly with the `BakedModel` rebuild in `simulate`'s
`need_merge` branch (the rebuilt model has a DIFFERENT concrete type,
`@NamedTuple{}` -> `@NamedTuple{BW::Float64}`, forcing recompilation of the
whole pipeline); or `Data.Floats` generating a `bw` that makes NMPC
non-convergent, though 50/70/120 are all fine.

**O7 — `src/analysis/` exports are unclassified and undocumented.
(2026-08-15, NOT MINE)** The untracked structural-analysis subsystem
(`analysis_common.jl`, `identifiability.jl`) drives two suite failures:
audience classification (40 internal against a baseline of 18) and Aqua's
undocumented-names check (`:analyze`, `:lie_observability`,
`:AbstractUnimplementedAnalysis`). Concurrent work; recorded here only so
it is not mistaken for fallout from the fixes above.

---

## Priority tiering

- **P0** — would have caught a defect already found. Run these first; they
  are the regression net for known failure modes.
- **P1** — probes a subsystem where the same defect class is plausible but
  unverified.
- **P2** — confirms behaviour believed correct; lower yield, run when
  cheap.

---

## 1. Wiring: does every declared input actually reach the dynamics?

**P0 — 1.1 Every disturbance channel perturbs the trajectory. — RUN
2026-08-15, PASS** (`oneoff/t1_1_disturbance_reaches_plant.jl`). All three
models move monotonically with meal size, with no saturation: Hovorka
69/139/277/554 -> 2.96/5.54/10.4/20.0 mmol/L, UVA/Padova 12.5/25/50/100 ->
0.037/0.074/0.147/0.294 mg/dL, Bergman (RHS level) 1/10/100 ->
0.0086/0.086/0.855.

*Refinement to the proposal:* the closed-loop form does not apply to
design-only models — `simulate` correctly refuses Bergman as a plant. The
claim still needs checking one level down, on `continuous_rhs`, because a
design model with a disconnected meal channel would give every controller
built on it a meal-blind internal predictor. The script now splits on
`is_simulator_capable`.

*Sharpens O3:* Hovorka's 277-unit meal moves glucose 10.4 mmol/L = 187
mg/dL; UVA/Padova's 50-unit meal moves it 0.147 mg/dL. That is ~1270x
apart, a cleaner figure than the earlier estimate.

**P0 — 1.1 (original text) Every disturbance channel perturbs the trajectory.**
For each model, run identical seeds with and without a meal. Assert
`max|Δglucose| > 0` and that it scales monotonically with meal size.
*This is the exact test that was missing.* Extend to every entry in
`disturbance_input_names`, not just the meal channel.

**P0 — 1.2 Every control channel perturbs the trajectory. — RUN
2026-08-15, PASS** (`oneoff/t1_2_control_reaches_plant.jl`). Four claims,
all holding: the channel moves the dynamics, monotonically in magnitude,
glucose goes DOWN, and no Hovorka-only channel literal mis-routes.

Insulin held at 1x/5x/25x each model's own equilibrium basal for 4 h,
change in the glucose observable against holding zero:

    hovorka     -3.79 / -9.44 / -11.9  mmol/L
    bergman     -0.0015 / -0.0076 / -0.038  mg/dL
    uva_padova  -18.2 / -64.9 / -111.0  mg/dL

*Test-design error found and fixed, not a code bug:* the first version
checked `d(glucose)/dt` instantaneously and got exactly 0.0 on all three
models. That looks like a dead channel and is correct physiology — insulin
reaches glucose through an absorption chain, so changing the input cannot
move the glucose derivative in the same instant; it moves `dIsc1/dt`. The
check must integrate. Worth recording because "the derivative is zero" is
exactly the shape of evidence that would otherwise justify a wrong fix.

*(d) passes cleanly.* `src/api/registry.jl` defaults an actuator's channel
to `:U_i` and `src/simulation/ope.jl` defaults `insulin_channel = :U_i` —
both Hovorka-only literals of the class that caused `:G_t` and `:D_g`. Here
they fail LOUDLY: `ChannelActuatorConfig(:U_i)` is refused on Bergman and
UVA/Padova with "channel U_i is not in control_inputs". Latent for a
multi-channel model, harmless today.

*Bergman's numbers are small because its `equilibrium_basal` is 0* (it
folds basal into `Ib`), so the test falls back to a 1e-3 mU/min unit. The
sign and monotonicity still hold; the magnitude is not comparable.

*Evidence against the O6 hypothesis.* Per unit of its own equilibrium
basal, Hovorka drops glucose -3.79 mmol/L = -68 mg/dL where UVA/Padova
drops -18.2 mg/dL — Hovorka is ~3.7x MORE insulin-responsive, not less.
That is the opposite direction from the "UVA/Padova is hypersensitive"
reading of O6, and supports re-taking that measurement rather than
reasoning from it.

**P0 — 1.2 (original text) Every control channel perturbs the trajectory.**
Same shape for `control_input_names`: a nonzero `u` must move the state.
The insulin path is exercised constantly, but nothing asserts a *second*
channel would be, so a dual-hormone model would inherit this defect.

**P1 — 1.3 Disturbance magnitude is commensurate across models. — RUN
2026-08-15, PASS** (`oneoff/t1_3_meal_commensurate.jl`). Open loop at fixed
basal, no controller or estimator, so the comparison is of the MODELS'
meal response rather than of their controllers' rejection of it. That also
lets Bergman participate: `simulate` refuses it as a plant, `advance` does
not, and the meal response is a property of the dynamics either way.

Four measures, because peak alone can agree while the dynamics differ:
peak excursion, time-to-peak and incremental AUC, over 10-100 g.

*Hovorka vs UVA/Padova* (the two with a gut absorption chain):

    grams     peak     t-peak     iAUC
     10      1.45x      1.58x     2.01x
     50      1.23x      1.29x     1.47x
    100      1.17x      1.26x     1.28x

**The verdict is a shape, not a threshold.** An arbitrary tolerance cannot
separate "wrong units" from "different physiology", and choosing one
invites tuning it until the answer is the wanted one. The sharper test: a
units error is a CONSTANT multiplicative offset, so a residual scale error
would give the same ratio at every dose. It does not — iAUC goes 2.01x at
10 g to 1.28x at 100 g, converging by 1.57x. A ratio that converges as dose
grows is two saturating absorption chains with different parameters, which
is what these two models have. Units are commensurate; the residual is
physiology.

*BERGMAN HAS NO GUT SUBMODEL, and this is the run that makes it concrete:*

    hovorka      D(G1) ~ AG*D_g - G1/tmaxG ; D(G2) ~ ...   2-compartment
    uva_padova   Qsto1 -> Qsto2 -> Qgut                    3-compartment
    bergman      D(G)  ~ ... + D_g_b / V_G                 DIRECT

The minimal model injects ingested glucose straight into the central
compartment. Measured consequences: peak ~2x higher, time-to-peak FIXED at
75 min regardless of dose (the others' peak time moves with dose, as a
saturating chain does), and the LOWEST iAUC despite the highest peak — a
tall narrow spike where the others give a broad curve.

That is structural and documented, not a defect. But it means **Bergman
must not be used for meal-response work**, and a controller whose meal
rejection was tuned against it will not transfer. Worth stating in
FEATURES.md alongside the existing "design-capable only" note.

**P1 — 1.3 (original text) Disturbance magnitude is commensurate across models.**
A 50 g meal should produce a comparable *physiological* excursion on every
model. Currently a 277-unit Hovorka meal moves glucose 6.87 mmol/L while a
50-unit UVA/Padova meal moves it 0.15 mg/dL. Convert both to a common
scale and assert they agree within a stated factor. If they cannot, the
meal units are per-model and undeclared — the same gap insulin had.

**P1 — 1.4 No literal channel names remain. — RUN 2026-08-15, PASS after
two fixes** (`oneoff/t1_4_no_hovorka_literals.jl`).

The Hovorka-only name set is COMPUTED, not written down — whatever is on
Hovorka and on neither other model — so a model added later changes it
automatically. 14 names: `D_g G1 G2 G_t I_t Q1 Q2 U_g U_i s1 s2 x1 x2 x3`.

Of 56 occurrences outside the model files, all but three are prose. The
three functional sites both relied on luck:

  * `plottable` / `plot_glucose_trace` selected the glucose series as
    `haskey(y, :G_t) ? :G_t : first(sort!(collect(keys(y))))`. **Measured:
    for a Hovorka trace carrying every observable the alphabetical fallback
    returns `:G1` — a gut compartment**, which would be plotted against a
    glucose axis and a glucose target band. Hovorka was saved only by the
    `:G_t` special case, and Bergman (`:G`) and UVA/Padova (`:G_u`) by the
    accident that their glucose observable happens to sort first. Now
    `_glucose_key(y, model)` asks `glucose_observable` first; the literal
    and the sorted fallback remain only for traces carrying no model.
  * `trace_metrics` built its probe as `Dict(:G_t => g)` while accepting
    any `model`. That probe defines the metric VOCABULARY `autotune`
    validates a weighting against, so a metric reading the model's own
    observable would have been absent from the list and a legitimate
    objective refused as unknown. Now uses the model's observable.
    Vocabulary is 31 on all three models before and after, so this closed a
    latent inconsistency rather than a live defect.

*Separately, this run found a suite-hanging bug in my own §1.3-era figure
test.* `Plots.savefig` made GR spawn its Qt display server (`gksqt`), which
never exits without a display: the suite then sits at 98% CPU behind a
stuck child, looking like a slow test rather than a hang. Cost two
investigations, at 29 and 90 minutes, before the child was identified.
`ENV["GKSwstype"] = "100"` is now set in `runtests.jl` and in the figure
test. Any test that plots needs this.

**P1 — 1.4 (original text) No literal channel names remain.**
Grep `src/` for `:D_g`, `:U_i`, `:G_t`, `:Q1` used as comparison literals
outside the model files that define them. Every one is a latent
Hovorka-only default.

---

## 2. Units: is every quantity in the units its consumer expects?

**P0 — 2.1 Round-trip every declared unit pair. — RUN 2026-08-16, PASS,
no code change needed** (`oneoff/t2_1_unit_roundtrip.jl`).

Two claims, and the second is the one that matters.

*(a) Every declared pair round-trips exactly* — glucose (mmol/L <-> mg/dL,
both identities), insulin rate (mU/min <-> U/min), per-kilogram
(mU/min <-> pmol/kg/min at bw = 50/70/120), and meal quantity
(mmol <-> mg). All to within 1e-12 relative. Spot values confirm the
constants rather than just self-consistency: 5.5 mmol/L = 99.1001 mg/dL,
1 mU/min at 70 kg = 0.085714 pmol/kg/min (= 6/70), 50 g = 277.5 mmol =
50000 mg.

*(b) Every under-determined conversion REFUSES.* Seven cases, all
throwing: per-kilogram in both directions without `bw`; insulin
quantity<->rate in both directions without `dt`; and unknown symbols to
`glucose_unit`, `insulin_unit`, `meal_unit`. Identity conversions correctly
need neither.

That second half is the substance. Defaulting `bw` or `dt` is precisely how
13.368 mU/min entered a pmol/kg/min channel and drove glucose to
-14.6 mg/dL without erroring; the refusals are what make that class of
failure loud. Both were added during §1, so this confirms the guard rather
than discovering it.

**P0 — 2.1 (original text) Round-trip every declared unit pair.**
For each `(from, to)` in the `UnitSystem` lattice, assert
`convert_value(to, from, convert_value(from, to, x)) ≈ x`, including the
body-weight-dependent `PmolPerKgPerMin` pairs. Assert the weight-dependent
ones *throw* without `bw`.

**P0 — 2.2 Equilibrium basal agrees across models after conversion. —
RUN 2026-08-16, PASS on the cross-check, FAIL on the therapy basal**
(`oneoff/t2_2_equilibrium_basal_agrees.jl`).

*The cross-check passes, and it is the strong result.* Asking two
independently-parameterised models "what insulin holds you at fasting
glucose", then removing their different channel units:

    hovorka      5.84803 mu_per_min      = 5.8480 mU/min
    uva_padova   0.44083 pmol_per_kg_min = 5.1431 mU/min
    bergman      0.0                     (folds basal into Ib; excluded)

**1.14x spread.** Nothing makes that true by construction — before
`insulin_units` was declared the same comparison was off by ~57x — so it is
real evidence the unit work is right, not a self-check.

*The therapy basal fails, and this quantifies O6.* `check_basal_scale` is
two-sided (flags ratio > 10 OR < 1/10). Measured on UVA/Padova:

    raw weight rule   13.368 mU/min -> ratio 30.32   flagged (correct)
    default_therapy    0.0202 pmol/kg/min -> ratio 0.0458

So `default_therapy` returns a basal **21.8x BELOW that model's own
equilibrium**, and the package warns on every construction. The cause is
the tuned `basal_scale = 0.0176` applied on top of the now-correct unit
conversion — the tuner's honest optimum for its objective, which is a
statement about the objective rather than about physiology.

*This sharpens the tension in O6 rather than resolving it.* §1.2 measured
Hovorka as ~3.7x MORE insulin-responsive than UVA/Padova per unit of its
own equilibrium basal. A model that is LESS responsive should not need
21.8x LESS basal. Both measurements cannot be describing the same thing, so
one of them is measuring something other than insulin sensitivity.

*My first version of this test asserted only `ratio <= 10`* and passed. A
one-sided assertion on a two-sided guard would let a basal 20x too SMALL
through — exactly the case that exists. Fixed to assert the band.

**P0 — 2.2 (original text) Equilibrium basal agrees across models after conversion.**
`equilibrium_basal` converted to mU/min should agree within a stated factor
across models — it currently does (5.14 vs 5.85 mU/min), and that
agreement is what proved the insulin-unit fix correct. Pin it.

**P1 — 2.3 Dimensional analysis is genuinely absent. — RUN 2026-08-16,
CONFIRMED; 11 of 12 equations validate, 1 genuine finding**
(branch `units/dq-check`, commit `739867f`, **do not merge**)

*The premise holds, with one correction.* `check_units(_...) = true` is a
total stub — but it lives in **`ModelingToolkitBase`**, not
`ModelingToolkit`, which is why the extension first appeared to be absent.
The real checker is 386 lines in `MTKDynamicQuantitiesExt` and fires
**automatically inside `System()` / `mtkcompile`** once DynamicQuantities
is loaded. Nothing has to call it; the package simply stops precompiling.

*Porting is not a translation.* Two constraints, both discovered only by
doing it:

  * **`IU` cannot be represented.** Hovorka declares insulin as its own
    base dimension (`@dimension IU`); DynamicQuantities has fixed SI base
    dimensions and no mechanism for adding one. Mapping `U -> mol` is
    tempting and defensible — the package already asserts
    `PMOL_PER_MILLIUNIT = 6.0` — but it would make insulin and glucose
    **dimensionally identical**, so any equation confusing the two would
    then *pass*. Relabelled to candela instead (unused by the model);
    injective, so every consistency claim survives.

  * **Only SI-base annotations work.** MTK wraps composite expressions in
    `oneunit()` but not derivatives, so a derivative keeps its scale
    factor while the matching product is normalised to `1.0`. `mmol/min`
    therefore never equals `mmol/min`. Annotating in the units a
    physiologist would write produced **24 spurious warnings**; the
    identical model in `mol`/`s`/`m^3` produced **1**. This is also why
    the branch is unmergeable: `EGP0` now reads `mol/(kg*s)` while its
    value is in `mmol/(kg*min)`, so the annotations no longer document
    the model.

*The finding.* With both artifacts removed, **11 of 12 equations
validate**. The exception is eq #1, the `D(Q1)` mass balance:

    ifelse(G_t >= 4.5, F01, F01*G_t/4.5) / (VG*G_t)
    ifelse(G_t >= 9.0, -0.003*(G_t - 9.0)*VG*BW, 0.0)

`4.5` and `9.0` are **mmol/L thresholds written as bare numbers**,
compared against and subtracted from a concentration; `-0.003` is a
dimensioned renal-clearance constant written the same way. Numerically
harmless today, because this model is consistently mmol/L. The risk is
that they are **unverifiable claims inside a package that also carries
mg/dL models** — the same class as the meal-channel and insulin-unit
defects already fixed, both of which were also invisible until something
checked. Whether literals should carry units is a modelling call.

*What a clean result would and would not have meant.* The checker
verifies that both sides of each equation agree **given the declared
annotations**. It cannot detect a wrong annotation: declare a parameter
`min^-1` when it is physically `L*min^-1*mU^-1`, write the equation to
match, and it passes. So "11 of 12 validate" means internally consistent,
**not** faithful to Hovorka (2004).

**P1 — 2.3 (original text) Dimensional analysis is genuinely absent.**
`ModelingToolkit.check_units` returns `true` for any argument in 11.37.1;
the real checker moved to `MTKDynamicQuantitiesExt`, and Hovorka's 37
`[unit=...]` annotations are Unitful, which MTK no longer depends on.
*Investigate:* port the annotations to DynamicQuantities on a branch, run
the real checker, and record what it finds. This is the single highest-
yield investigation on this list — the annotations assert 37 dimensional
claims that nothing has ever verified.

**P1 — 2.4 Every metric is unit-correct. — RUN 2026-08-16, THREE BUGS
FOUND AND FIXED** (`ea0d822`; regression test in `test_units_bridge.jl`)

One physiological trajectory (24 h, 4.35–9.5 mmol/L), expressed in both
unit systems, all 32 metrics computed on each. **20 matched** (unit-free or
canonicalising), **11 scaled by exactly 18.0182** (native units), and
**four were neither** — of which one was a false alarm:

    gmi    6.09    vs  53.48     ratio 8.78     BUG
    hbgi   0.800   vs  308.0     ratio 385      BUG
    lbgi   0.427   vs  0.0       ratio 0        BUG
    ise    2596.35 vs  842921.0  ratio 324.656  CORRECT

*`ise` is correct.* 324.656 = 18.0182², which is right for an integral of
*squared* error. A linear-only check calls this a defect; the regression
test now asserts `F^2` explicitly so it is not "fixed" by someone later.

*The three real ones share a root cause: a threshold or factor in one unit
system applied to values in the other.* `gmi` multiplied by a hardcoded
`18.0182` unconditionally, converting an mg/dL trace to mg/dL a second
time — 53.48 back-solves to a mean of ~2098 mg/dL. `lbgi`/`hbgi` passed
`_glucose_series` **raw** into `low_risk`/`high_risk`, whose parameter is
literally named `g_mmol`.

*The guard could not catch it, and that is the instructive part.* The
existing `any(x -> x <= 1.0, g)` is itself an mmol/L threshold, so on an
unconverted mg/dL series it never fires. A guard written in the units the
bug corrupts is not a guard.

*Impact beyond the metric.* Bergman and UVA/Padova are **both** mg/dL, so
three metrics were wrong on two of three models — and `trace_metrics` is
the vocabulary `autotune` optimises against. A tuned row weighting `lbgi`
on those models was scoring a **constant 0.0**: a term that cannot move
the objective while appearing to be part of it. That reads as "the tuner
found nothing", not as a bug. This compounds **O2**, and is the first of
those reasons to corrupt the OBJECTIVE rather than the plant.

*Why a green suite never saw it.* Every existing metric assertion runs on
a single unit system, where a units bug is invisible by construction. The
differential form — same physical input, two representations — is what
made it fall out immediately. Worth preferring wherever a quantity has
more than one valid representation.

**P1 — 2.4 (original text) Every metric is unit-correct.**
Compute each of the ~31 metrics on the same physiological trajectory
expressed in mmol/L and in mg/dL. Unit-free metrics (TIR, CV) must match
exactly; dimensional ones must differ by exactly the conversion factor.
Anything else is a metric with a hardcoded threshold.

---

## 3. Estimators: is the estimate actually tracking?

**P1 — 3.1 Estimator error beats the open-loop prior. — RUN 2026-08-16.
EKF/UKF PASS, MHE FAILS. The test as specified would have been wrong.**
(`oneoff/t3_1_estimator_beats_prior.jl`)

*Method.* Controller held at constant basal, so the plant trajectory is
identical across runs and the estimator is the only variable. The
open-loop prior is the SAME filter with `R = 1e10`: gain -> 0, so it
propagates x̂₀ and never corrects. Measured through the real code path
rather than a reimplementation that could disagree with it.

*The aggregate is the WRONG statistic, and this item prescribed it.*

    EKF  aggregate ratio 0.966      "marginal"
    UKF  aggregate ratio 0.971      "marginal"

Both look inert. Per state they are not:

    Q1 (accessible glucose)   ratio 0.067   15x better than prior
    Q2 (inaccessible)         ratio 0.27    3.7x better
    x1,x2,x3,s1,s2,I_t        ratio ~1.00   not informed by glucose

Only glucose is sensed, so eight of ten states are unobservable over this
horizon — and `x1`/`x3` carry the LARGEST absolute errors, so they dominate
the aggregate and hide a clean 15x gain on the state that is observed.
**Written as specified, this test flags two correct filters**, and any
threshold loose enough to pass them also passes MHE. §3.3 has the same
weakness: on states that ignore the measurement, error cannot rise with
sensor noise. Assert per-state, on the observed states.

*MHE is genuinely broken.* It fits glucose while driving the unobservable
insulin-action states to absurd values:

    state   filter    prior     ratio
    x2      13.72     0.047     289x WORSE
    x1      19.12     0.224      85x WORSE
    x3       2.372    0.336       7x WORSE
    Q1       0.036    0.088      0.41  (better — it IS using the sensor)

Adding information made it 56x worse in aggregate than not measuring.

**O10 — MHE's arrival weight defaults to the identity in RAW state units.
(2026-08-16, OPEN — diagnosed, partially fixed, NOT adopted)**
`mhe.jl:73` — `Π = arrival_weight === nothing ? Matrix(1.0*I, size(Q)...)`.
Hovorka's states span orders of magnitude (`Q1` O(10–100) mmol against
`x1,x2,x3` O(1e-3) min⁻¹), so a unit deviation is ~1% of `Q1`'s magnitude
and ~100x `x1`'s. The optimiser buys glucose fit by moving the
insulin-action states essentially for free. This is the **isotropic
covariance default** class that has bitten this project before.

Confirmed by substitution — same MHE, `arrival_weight =
inv(scaled_covariance(m, 0.1))`:

    aggregate  23.128 -> 1.839   12.6x better
    x2           289x -> 5.08x     57x better
    x1            85x -> 5.46x     16x better
    Q2          9.48x -> 0.51     fixed (now beats prior)

*But it is not sufficient.* Scaled, MHE still degrades every unobservable
state ~5x versus not measuring at all. So the identity default is a major
cause and not the whole cause — the residual is consistent with a fixed
arrival weight being the wrong object here, where Rawlings/Mayne/Diehl use
a smoothed-covariance recursion. Window (5) and `max_iters` (100) are also
unexamined.

**O10 UPDATE (2026-08-16): THE WINDOW IS THE OTHER HALF.**
(`oneoff/t3_1c_mhe_window_sweep.jl`) MHE was configured with a 5-step
window at dt = 5 — **25 minutes**, SHORTER than the 30-minute NMPC horizon
§4.2 showed to be badly insufficient on this same plant, where
`tmaxI` = 55 min and `1/ka1` = 166 min. A state slower than the window
contributes almost nothing distinguishable to the fit, so the optimiser
moves it at negligible cost and only the arrival term objects.

Sweeping both, against an open-loop prior of x1 = 0.2238, x2 = 0.04739:

    arrival weight   window     x1       x2      x2 vs prior
    identity          25 min   19.12    13.72      289x
    identity          60 min   10.9      4.437      94x
    identity         120 min    9.162    4.412      93x
    identity         180 min    9.188    4.412      93x   (plateau)
    scaled            25 min    1.222    0.2407      5.1x
    scaled           120 min    0.4161   0.09904     2.1x
    scaled           180 min    0.3792   0.08771     1.85x

**Both defects are real and compound.** Window alone: 289x -> 93x, better
and still catastrophic. Weight alone: 289x -> 5.1x. Together:
**289x -> 1.85x, a 156x improvement.** Fixing either in isolation would
have looked like progress while leaving the other in place — and changing
only the arrival-weight default, which is what O10 originally proposed,
would have been the more dangerous of the two because the number improves
enough to look solved.

**The floor matches §4.2 exactly: >= 24 steps (120 min), about 2x `tmaxI`,
for the estimator window and the controller horizon alike.** One plant
timescale sets both. Note also that under the identity weight a LONGER
window makes `Q1` slightly WORSE (0.0359 -> 0.0469): given freedom the
optimiser trades observed-state accuracy for fitting the unobserved ones.
Under the scaled weight it improves (0.0330 -> 0.0278), as it should.

*Residual, and it may be irreducible for now.* Fully fixed, MHE is still
~1.7-1.85x WORSE than propagating the prior. Under O11 — no process noise
— the prior is near-optimal, so any estimator adding measurement
information also adds noise. Do not tune this residual away before process
noise exists; it is the expected behaviour of a correct filter on a plant
with nothing to estimate.

*Not adopted, deliberately.* The arrival cost is MHE's analogue of P₀ and
encodes trust in the pre-window estimate — an estimation-design decision,
and the residual shows "scale it" is not the answer on its own. Recorded
with the measurement rather than installed.

*Bearing on O8.* The probing result measured 0.004% estimation improvement
and concluded the payoff must come from nonlinearity. That reasoning
assumed a competent estimator. EKF/UKF are competent **on Q1/Q2** and inert
on everything else — and the probe targeted `x3`, which is in the inert
set. O8's conclusion stands but its scope narrows: on this sensor, no input
design can inform `x3` much, because glucose does not observe it.

**P1 — 3.1 (original text) Estimator error beats the open-loop prior.**
For every (estimator, model): assert aggregate state error is materially
lower than propagating the initial state with no measurements. An
estimator that ignores its measurements passes every current test.

**P1 — 3.2 Filter consistency (NEES).**
`E[NEES] = n` for a consistent filter. A stock UKF measured 7.76 against
n = 10. Run all filters and record; a filter far from `n` is
over/under-confident, which is invisible in RMSE.

**P1 — 3.3 Estimators degrade gracefully with sensor noise. — RUN
2026-08-16 on HOVORKA, PASS.** (`oneoff/t3_3_noise_degradation.jl`)

*Asserted PER STATE, not in aggregate — the item's phrasing would not
work.* §3.1 measured eight of Hovorka's ten states as uninformed by a
glucose sensor. Their error cannot rise with sensor noise, because they
never use the sensor. An aggregate monotonicity assertion is therefore
dominated by states that are CONSTANT in the swept variable, and would
either fail on correct filters or need a tolerance so loose it tests
nothing. Same specification error §3.1 had; both items assume the sensor
reaches every state.

`R` was scaled with the true noise (`R = sd^2`), so the filter is
correctly informed about its own sensor. Sweeping 0.01 -> 1.0, a 100x
range:

    noise    EKF Q1     UKF Q1     x3 (both)
    0.01     0.001017   0.001017   0.4731
    0.05     0.004245   0.004245   0.4735
    0.10     0.006725   0.006725   0.4740
    0.30     0.01306    0.01306    0.4762
    0.60     0.01965    0.01964    0.4787
    1.00     0.02527    0.02519    0.4803

**Monotone at every step for both filters.** `Q1` rises 24.85x (EKF) and
24.78x (UKF) over a 100x noise range — sublinear, which is what a filter
that is correctly told its own `R` should do.

*It independently corroborates §3.1.* `x3` moves **1.5%** across the whole
sweep while `Q1` moves 25x. Two measurements taken different ways now
agree on which states a glucose sensor reaches, so §3.1's "eight of ten
uninformed" is not an artefact of that harness.

*EKF and UKF agree to four digits* (0.02527 vs 0.02519 at the noisiest
point), as they did in §3.1. Expected for a mildly nonlinear plant near an
operating point, and a reason not to prefer the UKF's extra cost here
without a case that exercises the nonlinearity.

**P1 — 3.3 (original text) Estimators degrade gracefully with sensor noise.**
Sweep noise; assert error increases monotonically. A filter whose error is
*flat* in measurement noise is not using the measurements.

**P2 — 3.4 Bridged estimators estimate in design coordinates.**
Assert a `BridgedEstimator`'s `x̂` has the DESIGN model's dimension, and
that its observable prediction matches the plant's reading after
conversion.

---

## 4. Controllers: is the loop closed?

**P0 — 4.1 Every controller rejects a disturbance. — RUN 2026-08-16.
THREE FAILURES, one with the meal-channel bug's signature.**
(`oneoff/t4_1_controller_rejects.jl`)

*Baseline changed from the item's text, deliberately.* Compared against
OPEN LOOP AT EQUILIBRIUM BASAL, not zero input. Zero insulin is not a
control policy; beating it proves only that a controller delivers insulin.
Basal is what a patient has without a controller. Same meal, same seed,
same plant, and the SAME EKF on every row including the baseline — because
`simulate` refuses `estimator === nothing` for anything but APID, so a
controller comparison necessarily includes an estimator and the only
honest control is to hold it fixed.

    model        basal TIR   NMPC      APID      BasalBolus
    hovorka        0.3151    +0.178    -0.0137   +0.274
    bergman        FAILED       —         —         —
    uva_padova     0.4521    -0.0274   -0.0274   -0.151

**(a) APID does not reject a disturbance on Hovorka.** TIR 0.3014 against
0.3151 for doing nothing — 1.4% WORSE. It runs, returns valid control, and
passes every test in the suite.

**(b) Every controller is worse than basal on UVA/Padova, and NMPC and
APID return BIT-IDENTICAL TIR (0.4247).** Two structurally different
controllers cannot agree to four digits unless the control output is not
differentiating the trajectory. That is the meal-channel fingerprint —
identical traces with and without the input that supposedly matters.

**(c) UVA/Padova is driven NON-PHYSICAL.** `Gp = -2.6192 at t = 295`,
against a state the model itself declares non-negative. The warning fires
during these runs. If the plant diverges, TIR is set by the divergence and
not by the controller — which would explain (b) as a symptom rather than a
separate defect, and means the UVA/Padova rows of this table measure
nothing about control.

**(d) Bergman cannot run the baseline at all** — `ArgumentError` from
`simulate`. A composability gap rather than a control failure, but it means
one of three models is untested here.

*Order of investigation.* (c) first: a plant reaching negative mass
invalidates every UVA/Padova number in this table and plausibly causes (b).
Then (d), then (a), which is the only finding that is unambiguously about a
controller.

*This is why the item is P0.* Every one of these passes the existing suite.

**P0 — 4.1 (original text) Every controller rejects a disturbance.**
For each (controller, model): compare against zero-input open loop.
Assert the controller *improves* time-in-range. Any controller that does
not is either broken or its gains are wrong — and after the meal-channel
fix, every prior tuning row on Bergman and UVA/Padova is suspect.

**P0 — 4.2 Every controller responds to its setpoint. — RUN 2026-08-16
on HOVORKA (definitive model). Setpoint tracking works; TWO OTHER THINGS
DO NOT.** (`oneoff/t4_2_setpoint_response.jl`)

Fasting, no meal, so the setpoint is the only driver. Mean glucose over the
final 2 h, targets 5.0 vs 8.0 mmol/L:

    controller    target 5.0   target 8.0   delta
    NMPC             9.461       11.19      +1.73   tracks
    APID            10.38        11.58      +1.20   tracks
    BasalBolus       2.777        2.777      0.0    ignores (feedforward)

**(a) The item's own question passes.** Both feedback controllers move
glucose in the direction of the setpoint. `BasalBolus` ignoring it is
CORRECT — it is a feedforward clinical baseline whose constructor takes no
target — and is recorded as expected behaviour, not a failure.

**(b) APID IS NOT DISCONNECTED, which settles the §4.1 question.** §4.1
found APID failing to reject a meal on this model (-0.0137 TIR). Since it
responds to a reference change, the wiring and architecture are intact and
the failure is specific to the TRANSIENT — consistent with the
adaptation-chasing hypothesis rather than with a structural defect.

**(c) A 4-5 mmol/L STEADY-STATE OFFSET on both feedback controllers.**
Target 5.0 settles at 9.46 (NMPC) and 10.38 (APID) with no disturbance
acting. The tracking gain is ~0.58: a 3.0 setpoint change moves glucose
1.73. Directionally correct, quantitatively far off. That is the signature
of absent integral / offset-free action, or of insufficient control
authority (saturation at `u_max`, or gains too weak). The package HAS
`offset_free.jl` with an integrating-disturbance formulation, so the
question is whether the plain `NMPCController` path uses it. *This was not
what the item asked, and it is a bigger finding than what it did ask.*

**(d) `BasalBolus` drives fasting glucose to 2.777 mmol/L — HYPOGLYCEMIA.**
Below the 3.9 threshold, with no meal to cover. The same controller scored
BEST on §4.1's meal scenario (+0.274 TIR). A controller that wins on a
meal scenario while being unsafe at rest is exactly what a
single-scenario metric cannot see, and TIR over a meal run rewards it.
Check its default basal against `equilibrium_basal(hovorka)` = 5.848
mU/min before using it as the clinical baseline anywhere.

**(c) and (d) RESOLVED 2026-08-16 — both are tuning, not structure.**
(`oneoff/t4_2b_horizon_sweep.jl`)

*(c) is the NMPC HORIZON.* Hovorka's insulin needs `tmaxI` = 55 min to
peak and `1/ka1` = 166 min to clear. §4.2 used a 6-step horizon at
dt = 5 — **30 minutes**, shorter than the time for the controller's own
insulin to act, so it cannot see the consequence of any move it makes.
Sweeping the horizon at target 5.0:

    horizon  window    glucose   offset
      6       30 min    9.461    +4.46
     12       60 min    5.411    +0.411
     24      120 min    4.924    -0.076
     36      180 min    4.935    -0.065
     48      240 min    4.467    -0.533

The offset falls **58x** between 30 and 120 minutes and is essentially
zero once the horizon covers roughly 2x `tmaxI`. There is no missing
integral action and no authority limit — the horizon was simply shorter
than the plant. **~24 steps (120 min) is the floor for this model at
dt = 5.**

*A second thing the sweep exposed.* At horizon 48 the run warns "MPC hit
its evaluation budget; returning best of 150 evaluations", and the offset
gets WORSE (-0.533) than at 36. `max_evals` does not scale with horizon,
so past some length the optimiser degrades faster than the longer horizon
helps. Any horizon default must move `max_evals` with it.

*(d) is `BasalBolus`'s default basal.* `basal_rate` = **12.7055** against
`equilibrium_basal(hovorka)` = **5.84803** — **2.17x the rate that holds
this model steady**, delivered continuously. That is the fasting
hypoglycemia (2.777 mmol/L) in one number, and it is arithmetic rather
than dynamics.

*Correction to the §4.2 entry above.* Those runs used DEFAULT constructor
costs, not the tuned rows in `tuned_values.jl`. So §4.2 measured an
untuned configuration; the honest claim is "an NMPC with default costs and
a 30-minute horizon sits 4.5 mmol/L above target", not a claim about the
controller. The horizon sweep is what makes it actionable.

**P0 — 4.2 (original text) Every controller responds to its setpoint.**
Move `target_glucose` and assert the steady-state glucose moves with it.
A controller ignoring its target passes every current test.

**P1 — 4.3 Constraint controllers actually constrain.**
For `TubeMPCController` and `ZoneCost`, assert the constrained band is
respected more often than by an unconstrained controller with matched
weights. The tube's band was `[3.9, 10.0]` mg/dL on two models for an
unknown period without anything noticing.

**P1 — 4.4 Gain scheduling switches, and with hysteresis.**
Drive glucose across operating-point boundaries and assert the active
point changes, that an up-sweep and down-sweep differ (hysteresis), and
that no switch occurs within the deadband.

**P2 — 4.5 `u_max` binds.**
Assert commanded input never exceeds it, and that lowering it degrades
control — confirming it is enforced rather than decorative.

---

## 5. Models: is the physiology right?

**P1 — 5.1 Fasting equilibrium is an equilibrium.**
For each model, assert `FASTING_STATE_MMOL` has a small residual under
`equilibrium_residual` at the corresponding basal input. A "fasting state"
that is not stationary makes every run start with a transient that will be
misread as controller behaviour.

**P1 — 5.2 Insulin monotonically lowers glucose.**
Sweep constant basal; assert steady-state glucose decreases monotonically.
Cheap, and would immediately expose a sign error or a units mismatch.

**P1 — 5.3 UVA/Padova's insulin sensitivity.**
*Open question.* A physiologically-sensible basal (ratio 2.6 against its
own equilibrium, matching Hovorka's 2.17) scores 58.11, while tuning drives
it 20× *below* its own equilibrium to reach 5.966. Either the model is far
more sensitive than Hovorka or `equilibrium_basal` solves something the
closed loop does not experience. Resolve by sweeping basal and plotting
steady-state glucose against it for all three models on one normalised
axis.

**P2 — 5.4 Baked/symbolic parity over a grid.**
Already tested at sample points; extend to a randomised `(x, u, d)` grid
including boundaries (zero glucose, zero insulin, maximum meal).

---

## 6. Generation and artifacts

**P0 — 6.1 Regeneration is idempotent from a clean tree.**
Delete artifacts, regenerate, assert byte-identical to committed. This
caught nothing only because `regenerate.jl` had **never run anything** —
it used `include`, so both scripts' `PROGRAM_FILE` guards were false and
it reported success while doing nothing for its entire existence.

**P1 — 6.2 Every `ModelSpec` field reaches the artifact.**
Assert each field is either emitted as a constant or provably unneeded at
runtime. `insulin_units` was added to the spec and reached the generator
but not `test_generation.jl`'s hand-copied kwarg list, producing a false
staleness failure.

**P1 — 6.3 The C emitter's output compiles and agrees numerically.**
`cc -fsyntax-only` currently checks syntax. Compile it, call the RHS, and
compare against the Julia path on a grid. Syntax-valid C that computes the
wrong derivative passes today.

---

## 7. Tuning and provenance

**P0 — 7.1 Re-tune everything after the meal-channel fix.**
Every Bergman and UVA/Padova row in `tuned_values.jl` was produced with no
meal disturbance. Those gains were optimised against a scenario that did
not occur.

**P1 — 7.2 A tuned gain beats its own baseline out-of-sample.**
Re-evaluate each entry on unseen seeds. `register_tuned!` guarantees only
in-sample improvement; a gain that wins on four seeds and loses on twenty
is overfitted to the tuning noise.

**P1 — 7.3 The objective is sensitive to every tuned parameter.**
Perturb each parameter and assert the objective moves. A parameter with no
effect is a free variable the optimiser will wander — a `P0_scale` was
tuned here for some time while the build closure never read it.

**P2 — 7.4 Warm-starting is monotone.**
Run two consecutive passes; assert no score worsens.

---

## 8. Reporting, plotting, OPE

**P1 — 8.1 Plots are unit-correct per model.**
Render every plot for every model and assert the axis label, target band
and reference line match the model's own units. The band was millimolar
literals until 2026-08-11, drawing a mg/dL "target range" as a sliver at
the axis bottom.

**P1 — 8.2 Reports and plots agree.**
`metrics_report`'s TIR must equal the fraction of the plotted trace inside
the drawn band. They are computed independently and have never been
cross-checked.

**P1 — 8.3 OPE tier ordering cannot invert.**
Assert `tier_rank` is strictly ordered and that `_twinned_tier` promotes
`:surrogate` only, never `:paired_exact` or `:model_transfer`.

**P2 — 8.4 Unconverged twins are never reported as converged.**
Force non-convergence; assert the warning appears and the tier is not
upgraded.

---

## Suggested order

1. **§1.1–1.2** — the defect class that just cost the most.
2. **§7.1** — re-tune; current gains for two models are invalid.
3. **§2.3** — the 37 unverified dimensional claims.
4. **§4.1–4.2** — closed-loop sanity for every pairing.
5. **§5.3** — the outstanding UVA/Padova sensitivity question.

Items proving durable belong in the suite; the rest should leave their
findings recorded here or in `FEATURES.md`, not silently in a branch.

---

## 9. Gaps not covered by above proposals — review 2026-08-14

Three test gaps remain after the `§1–§8` proposals. Each is the same defect class — a plausible number with a disconnected wire — but none of the above asks it.

**9.1 BakedModel observed-value input zeroing (`src/models/baked_model.jl:268`, `gen/generate.jl`).**
`observable_value(BakedModel, sym, x)` zero-fills control/disturbance inputs when evaluating emitted observed functions. If an observed equation ever references `U_i`/`D_g`, the value is silently wrong. Test: emit `observed_inputs::Dict{Symbol,Vector{Symbol}}` from `gen/generate.jl` and assert `observable_value` either throws when `zc`/`zd` would be read or is proven unused. Existing `baked/symbolic` parity grid (`§5.4`) does not check this path.

**9.2 `plot_glucose_trace(reference)` has no regression (`src/visualization/plotting.jl:44`).**
The new `reference` hline is unexercised — no test asserts the line is drawn, that it defaults to `nothing` (not the band midpoint), or that its value is in the trace's own units. Add one render per model asserting the reference line's y equals the controller's setpoint and that `reference=nothing` draws band only.

**9.3 Multi-channel `DisturbanceChannel` is still stub-wired (`src/simulation/backbone.jl:398,586`).**
The new `length(dnames)==1 || throw` correctly refuses a `DisturbanceProfile` with multiple disturbance inputs, but there is no test that a second channel driven via `DisturbanceChannel` actually reaches the dynamics additively vs override. With the fix, single-channel is safe; multi-channel composition remains unverified.

---

## 10. Static review 2026-08-15 — whole-repo read (no execution)

Read every `src/**/*.jl` via `Meta.parseall` (no syntax errors) and contrasted trait wiring against the sibling repos. No blocking parse failure. Three findings below are **one-off investigations**, not regressions — each proposes a test that would have caught the class, per §1's principle that a call succeeding is not evidence a wire is connected.

**10.1 Hard `using Plots` vs extension [STYLE, P1] (`src/InsulinGlucoseControl.jl:3`).**
This package `using LinearAlgebra, Unitful, ModelingToolkit, Plots, Random` makes `Plots.jl` mandatory for every install and precompile, including headless/CI/cluster jobs that never draw. `EconomicModels` and `NeuralSimulations` correctly use `[weakdeps]/[extensions]` (`*PlotsExt`) so plotting loads only on `using Plots`. Inconsistency is load-bearing on the 7 GB dev machine (Plots adds measurable precompile and memory). *Investigate:* move to `weakdeps` + `InsulinGlucoseControlPlotsExt`, keep stubs in `src/visualization/plotting.jl` that throw with `using Plots` advice (as siblings do). No runtime break today; measure `Pkg.precompile` time and heap before/after.

**10.2 Baked `RK4Integrator(substeps::Int)` is count-based (`src/models/baked_model.jl:74`).**
`NeuralSimulations` moved to `max_step::Float64` with `ceil(dt/max_step)` because a count makes step size depend on caller's `dt` — `dt=5min` with `substeps=10` gave 0.5 ms-equivalent divergence in the membrane case. Here a future multi-rate `dt` (exercise vs glucose) inherits the same risk: accuracy silently degrades as `dt` grows. *Investigate:* add a one-off convergence sweep `advance(m, x, u, d, t, dt)` at `substeps=10,20,40` and assert `||x_20-x_40|| < ||x_10-x_20||` and that `dt` refinement at fixed `substeps` does not change step accuracy; evaluate `max_step` parity.

**10.3 `u = collect(float.(x))` shadows control name inside RK4 (`src/models/baked_model.jl:214`).**
Local `u` reuses the outer control-channel name; not a bug (local scope) but a misread trap in the integrator hot loop. *Investigate:* rename to `xc`/`xcur` and re-run `test_baked_equivalence` grid.

**10.4 `src/sysid/` and `src/analysis/` declared stubs are load-bearing (O7).**
`identifiability.jl:207`, `sysid/system_identification.jl:78`, `control/missing_architectures.jl` declare intentionally-unimplemented analyses that are callable and throw `ArgumentError` with citations. Correct vs a silent no-op. *Investigate:* keep as-is but add a one-off that every `AbstractUnimplementedAnalysis` subtype appears in `AUDIENCE` and is listed by `Aqua.test_undocumented_names` baseline — prevents O7's 40-vs-18 drift recurring.

**10.5 Shallow `check_patient_params` + `model_consistency=:off` default (`src/simulation/backbone.jl:335,398`).**
`patient_params_policy=:warn` reports only conflicting keys and `model_consistency` defaults to `:off`. A batch built from `generate_cohort` with a single model object will silently share physiology. *Investigate:* one-off that `simulate(m, ..., patient_params_policy=:error)` throws on a mismatched `Patient` and that `run_batch` with per-patient `model_ctor` moves `max|Δglucose|` vs single-model batch ( §1.1 shape).

---

## 11. Leftover from the analysis subsystem — handed off 2026-08-15

`src/analysis/` (reachability, observability, identifiability) landed on
2026-08-14 with `test/test_analysis.jl` at **113/113**. A later pass on
2026-08-15 added the symbolic Lie path and left two loose ends before the
session was scoped to the sibling repo. Both are mechanical; neither is a
design question. Recorded here rather than fixed because the edit window
for this repo was closed at the time.

**11.1 Two exports added without classification or example [P1] (`src/InsulinGlucoseControl.jl:1156`).**
`symbolic_lie_observability` and `MAX_SYMBOLIC_EXPR_CHARS` were added to the
export list and to neither `src/api/audience.jl` nor `test/test_examples.jl`.
Consequence, deterministic and already reproducible:

  * `test/test_audience.jl:45` — `length(internal) <= INTERNAL_BASELINE` (18).
    `symbolic_lie_observability` is a callable, so it lands in `internal` and
    pushes the count over. `MAX_SYMBOLIC_EXPR_CHARS` is an `Int` const and
    only counts if `callable_surface()` admits non-callables — check rather
    than assume.
  * `test/test_examples.jl:1261` — `length(uncovered) <= BASELINE` (217),
    same two names, same reason.

*Fix, not investigate:* add both to the analysis block already present in the
`:user` list in `src/api/audience.jl`, and add `@ex` entries beside the other
`ANL_`-prefixed analysis examples in `test/test_examples.jl`. Do NOT raise
either baseline — this is exactly the drift §10.4 asks to prevent, and the
baselines are what makes "it defaulted to internal" non-silent.

Note for whoever picks this up: the analysis examples in `test_examples.jl`
use `ANL_X0` / `ANL_A` / `ANL_B` / `ANL_C` fixtures, deliberately prefixed
because `EX_X0` and `EX_A` already exist at top level in that file and
reusing those names shadowed them for every later example.

**11.2 — VERIFIED 2026-08-15 by the agent that picked this up. The
`_eval_symbolic` rewrite WORKS; a different gap remains.**

Run exactly as §11.2 specified,
`symbolic_lie_observability(HovorkaModel(NamedTuple()), nominal_state(m))`:

    ArgumentError: d(L_f^2 h)/dx did not reduce to a number;
    unresolved symbol(s) [:kb1]

The symbol list is **not empty**, which by §11.2's own criterion means the
layered evaluation is correct. The error is now an accurate, actionable
diagnostic rather than the earlier empty-list confusion.

With patient params supplied (`HovorkaModel((BW = 70.0,))`):

    order = 1  ->  RankAnalysis, rank 2/10, required_order 9,
                   order_capped = true, verdict :inconclusive
    order = 2  ->  throws, unresolved [:kb1]

So Hovorka symbolic **produces a certificate at order 1** and is no longer
unverified. Two findings on top:

  * `kb1` is a DERIVED parameter — `kb1 = ka1 * S_IT` (hovorka.jl:61) — and
    is deliberately excluded from the emitted defaults (hovorka.jl:443).
    It has no numeric value to substitute, which is why order >= 2 fails
    while order 1 (which never reaches `x1`) succeeds.
  * **`param_overrides` DOES NOT FIX IT, and that is the more important
    finding.** Supplying `Dict(:kb1 => ka1*S_IT, :kb2 => ..., :kb3 => ...)`
    with the numeric products throws the *same* error naming `:kb1`. The
    remedy the error message recommends therefore does not work. The merge
    in `_numeric_substitution` looks right
    (`byname[Symbol(k)] = Float64(v)`), so the break is between `byname`
    and the `parameters(sys)` matching. Not investigated further — this is
    the analysis subsystem's area, not the wiring sweep's.

*Next:* either resolve derived parameters from their symbolic definitions
during substitution, or make `param_overrides` actually reach the
substitution map. Until one of those, symbolic Hovorka is limited to
order 1.

**11.2 (original) The symbolic path is verified on Bergman only [P1] (`src/analysis/observability.jl`).**
`symbolic_lie_observability` certified **rank 3/3 at order 2/2** on
`BergmanModel` from `G` alone — a genuine certificate, and the thing the
numeric path structurally cannot produce. On `HovorkaModel` it threw with an
EMPTY unresolved-symbol list, which was diagnosed as a fully-substituted
expression that never constant-folded, so `isa Number` failed while nothing
was actually left to resolve. `_eval_symbolic` was rewritten in three layers
(unwrap → `simplify` → compile-and-call for the variable-free case) and
**that fix has never been executed.** Treat Hovorka symbolic as unverified.

*Verify:* `symbolic_lie_observability(HovorkaModel(NamedTuple()), nominal_state(m))`.
Expect either a rank report or a clean `MAX_SYMBOLIC_EXPR_CHARS` abort naming
the order it reached; an empty-symbol-list error means the layered evaluation
is still wrong. `MorrisLecar`-sized models are the useful middle case.

**11.3 State of the suite when handed over.**
Last full run: **4424 passed, 13 failed, 1 errored, 1 broken**. Of the 13, all
but one were pre-existing and unrelated to `analysis/` — six in
`test_scenarios.jl:17` ("resolve reproduces the hand-written literal") and six
in `test_consistency.jl` (NEES calibration convergence), corroborated by
`src/simulation/scenarios.jl`, `test/test_scenarios.jl` and
`src/estimation/consistency_calibration.jl` all carrying uncommitted edits
that predate the analysis work. The remaining failure and the error were the
stale generated API reference and an undocumented `AbstractUnimplementedAnalysis`,
both since fixed and re-verified (`test_analysis.jl` 113/113,
`test_api_reference.jl` 3/3, zero undocumented exports).

**11.4 Run protocol, learned the hard way.**
The host went down hard during this work. `JULIA_HEAP_SIZE_HINT=3G` was set on
the parent AND `--heap-size-hint=3G` passed via `julia_args` to the `Pkg.test`
child: the env var caps the parent, the flag caps the child, and setting both
DOUBLES the ceiling to ~6 GB on a 7.1 GB machine. No `oom-kill` was logged, so
causation is unproven — but under reclaim pressure a machine can livelock
before the OOM killer makes progress, and nothing reaches the journal then.
Use `julia_args` only, at **1200M**, one suite at a time, and check `free -h`
between runs. Targeted single-process runs of one test file cost ~15 s and
moved available RAM not at all.
