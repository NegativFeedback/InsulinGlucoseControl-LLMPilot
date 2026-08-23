# InsulinGlucoseControl — LLM-assisted pilot

> ## ⚠️ Not for medical use
>
> **This is simulation and control-research software. It is not a medical
> device, not clinical software, and must never be used to inform any real
> insulin dose or treatment decision for any person.** Nothing here has been
> validated against clinical data, reviewed by a clinician, or subjected to
> any regulatory process.

> ## ⚠️ Model fidelity is not guaranteed
>
> The physiological models are **reimplementations from published
> literature and are not guaranteed to be faithful to their sources.** Known
> deviations are recorded, but the register is certainly incomplete. One
> model (the UVA/Padova approximation) has a **confirmed defect** in its
> insulin-action equation — see `one-off-test.md`, O13. Any number this
> package produces should be treated as unverified until independently
> checked against the source publication.

## What this repository is, and why it exists

This is an **LLM-assisted pilot**, built to explore what architecture a
glucose–insulin simulation and control suite actually needs. It is a
prototype whose purpose was to *discover requirements by hitting them*, not
to be a finished tool.

**It has been superseded by a manual rewrite.** This repository is
published **solely for transparency**: so that the rewrite can be diffed
against it, and so anyone assessing that work can see exactly what was
LLM-generated, what it got wrong, and what was subsequently corrected by
hand.

**It is not intended to be used.** Not as a dependency, not as a starting
point, not as a reference implementation. It is an artifact of a process.


Note: This project is almost exclusively LLM generated code, with prompting for architectural decisions and one initially manually written physiological model.
It is being provided for transparency into the process of building the manual rewrite. While the rewritten code will be intended for non-validated research use,
this pilot version is not intended for use at all, at least with regards to insulin-glucose dynamics and control simulations and testing. It may provided some value
as a diff between the manually rewritten and LLM generated versions.

### What is honest about it

The defect register is published alongside the code. `one-off-test.md`
records what was tested, what broke, and — importantly — **what is still
broken**, with measurements. A sample:

- three glycemic metrics were silently wrong on every mg/dL model
- one controller fails to reject a meal disturbance
- another drives fasting glucose into hypoglycemia
- the tuned-parameter matrix is invalid on five separate counts
- the plant has no process noise, which undermines the estimation results

Those are documented rather than fixed, because fixing them is the
rewrite's job. A pilot published without its defect register would be a
worse artifact, not a better one.

### Provenance — read this before drawing conclusions from the code

**Almost every line in this repository was written by a large language
model** — Claude Opus 5, and Muse Code powered by Meta Muse Spark 1.2. The
work was deliberately produced this way, prompted and directed while the
author worked on other things, because the point of the pilot was to find
out what such a process produces and where it fails.

The exception is the **initial Hovorka model implementation**
(`src/models/hovorka.jl`), which the author wrote and supplied. It was then
modified by LLM, and those modifications are marked in the file where they
occur — the restored `-x1*Q1` term in the `D(Q1)` mass balance, and a
line-continuation bug that had silently turned a sum of terms into a chain
of left-divisions. Treat the current file as LLM-modified, not as the
author's original.

The author's contribution was otherwise **direction, not authorship**:
scope, priorities, and the judgment calls that needed a human — that meals
must be commensurate across models, that hardware-agnostic output is a
requirement rather than a preference, that a linear-only analysis has no
place in a package for nonlinear models, that a defective model be removed
from scope rather than patched.

**The rewrite inverts this.** It is hand-written by the author, with an LLM
used only for first-pass review and critique. That is the point of
publishing this snapshot: the diff between the two is a comparison of the
two processes, on the same problem, by the same person.

---

Closed-loop insulin delivery (artificial pancreas). Dual control = probing for **state** estimation. MS thesis, ACC 2027.

Start: `docs/src/orientation.md`. Math: `tex/main.tex`.

## Quickstart

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

```julia
using InsulinGlucoseControl
model = baked_hovorka((BW=70.0,))
sensor = SensorModel(model, [StateSensorConfig(:G_t, 5.0; noise_model=GaussianNoise(0.1))])
actuator = ActuatorModel(model, [ChannelActuatorConfig(:U_i)])
trace = simulate(model, NMPCController(model,6,5.0,6.0), initial_state(NMPCController(model,6,5.0,6.0)),
                 sensor, actuator, UKFConfig(model,sensor), initial_state(UKFConfig(model,sensor), nominal_state(model), scaled_covariance(model,0.1)),
                 Patient(:demo,(BW=70.0,),nominal_state(model),:synthetic), DisturbanceProfile([MealSignal(277,60)]), (0.0,720.0),5.0)
metrics_report(trace)
```

```bash
julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--heap-size-hint=1000M"])'
```

## Contents

Models: Hovorka (faithful), Bergman (design only), UVA/Padova S2008 (approx). Controllers: NMPC/tube/sMPC/APID/basal-bolus/composable/dual. Estimators: UKF/EKF/Kalman/MHE/FIE/PF. Plus sensors, actuators, cohorts, OPE, metrics, plotting.

Layout: `src/models/`, `src/control/`, `src/estimation/`, `src/simulation/`, `src/api/`, `gen/`, `tex/`, `docs/`. Baked artifacts in `src/models/baked/`; regenerate via `julia --project=gen gen/regenerate.jl`.

## Status

3400+ tests. Limitations: UVA/Padova needs a basal ~20x below its own equilibrium to control well (open question, see `FEATURES.md`); Julia-only interop; `Patient.model_params` doesn't reach plant; time-varying params unsupported; `RunToRunController` withheld.

Docs: `orientation.md` → `using_the_package.md` → `api_reference.md`; gaps in `FEATURES.md`; math in `tex/main.tex`.
