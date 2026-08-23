# test/runtests.jl — entry point for `pkg> test`.
#
# Ordered so that failures LOCALIZE. The smoke tests build the MVP stack
# one layer at a time (model -> sensor -> actuator -> estimator -> full
# loop), so a failure tells you which layer broke rather than just that
# something did. Run these before anything else; several of the
# "VERIFY LOCALLY" markers in src/ are settled here.
#
# The baked-equivalence suite self-skips when src/models/baked/ is empty,
# so it is safe to run before gen/generate.jl has ever been executed.

# HEADLESS GR FOR THE WHOLE SUITE. Any test that plots must not spawn a
# Qt display server: without a display it never exits and stalls the
# run behind a stuck `gksqt` child. Set before anything loads Plots.
ENV["GKSwstype"] = "100"

using Test

# LOADS THE SYMBOLIC EXTENSION. The three model files live in
# ext/IGCSymbolicExt.jl now, so `HovorkaModel` and friends do not exist
# until ModelingToolkit is loaded. Several suites exercise the symbolic
# path against the baked one, which is the comparison that keeps them
# honest -- so the extension is a TEST dependency even though it is not a
# package dependency. Plots and OrdinaryDiffEq likewise, for the plotting
# and adaptive-integrator suites.
using ModelingToolkit, OrdinaryDiffEq, Plots

include("test_budgets.jl")

# ── TOTAL-SUITE TIME BUDGET ──────────────────────────────────────────────
#
# On 2026-08-16 a single testset grew to 25m58s of a 34m run — 76% of the
# suite — and nothing reported it. It presented as "the suite got slower",
# and finding it meant reading per-testset timings out of the one run that
# happened to complete, because a killed run flushes no summary at all.
#
# ONE TOTAL BUDGET RATHER THAN 37 PER-FILE ONES. A per-file budget needs a
# number per file, and those numbers are machine-specific bookkeeping that
# goes stale. The total is the quantity anyone actually cares about, and a
# regression anywhere shows up in it. `@budget` remains available for
# targeted use on an individual testset once one is suspected.
#
# Baseline 7m48s on the development machine; 15 min leaves room for a
# slower one without hiding a 2x regression. Scale with IGC_BUDGET_SCALE
# rather than editing this.
const SUITE_BUDGET_S = 900.0
const _SUITE_T0 = time()

@testset "InsulinGlucoseControl" begin
    include("test_smoke.jl")
    include("test_scenarios.jl")      # standardised test conditions
    include("test_ordering.jl")          # the state-ordering contract
    include("test_generation.jl")        # generates into a scratch dir; must run BEFORE
    include("test_baked_equivalence.jl")
    include("test_linearization.jl")  # linearization subtool, gain scheduling, KF
    include("test_dual_control.jl")   # probe library, VoI selection, DualController
    include("test_tuning.jl")         # metric vocabulary, autotune, batch defaults
    include("test_reporting.jl")     # report generation + tuned-gain registry
    include("test_extensions.jl")     # covariance/NEES, FIM reward, LBFGSB, consistency
    include("test_uncertainty.jl")    # sensor / infusion / plant uncertainty
    include("test_faults.jl")         # sensor faults + exogenous coupling
    include("test_delivery.jl")       # stateful actuator delivery
    include("test_consistency.jl")    # NEES calibration; corrects a misdiagnosis
    include("test_gri.jl")            # Glycemia Risk Index (unverified weights)
    include("test_patients.jl")       # OhioT1DM ingestion, synthetic cohorts
    include("test_ope.jl")            # off-policy evaluation; reuses OHIO_FIXTURE,
                                      # so it must run AFTER test_patients.jl
    include("test_sysid.jl")          # sysID stub: interface + identifiability
    include("test_analysis.jl")       # reachability / observability / identifiability;
                                      # analytic answers + citation resolution
    include("test_api.jl")            # native + C-ABI interop surface
    include("test_api_conformance.jl")  # registry completeness guard
    include("test_composable_mpc.jl")  # prediction x path-cost composition
    include("test_composable_mhe.jl")  # window x arrival x constraint
    include("test_offset_free.jl")    # integrating disturbance, terminal cost,
                                      # MHE arrival recursion (Rawlings/Mayne/Diehl)
    # LAST: static analysis over the whole loaded package. Aqua always runs
    # (cheap); JET is gated behind IGC_JET=1 for memory — see the file.
    include("test_plotting.jl")      # comparison + estimator diagnostics
    include("test_comparison_figures.jl")  # the 3 controller/estimator figures
    include("test_mcmc.jl")           # Bayesian twinning
    include("test_units_bridge.jl")  # unit systems + design/plant bridge
    include("test_basal_bolus.jl")   # clinical baseline, IOB, announcement
    include("test_audience.jl")      # who each export is for
    include("test_examples.jl")       # every documented call, executed
    include("test_api_reference.jl")  # the generated reference is not stale
    include("test_doc_hooks.jl")      # tex <-> code linkage, both directions
    include("test_tooling.jl")       # StableRNGs, AllocCheck, doctests
    include("test_quality.jl")
    include("test_supposition.jl")   # Hypothesis-style properties via Supposition.jl
    include("test_properties.jl")    # legacy properties (non-Supposition)

    @testset "the suite itself stays within its time budget" begin
        # Reported as a test so a runtime regression is a RED BUILD, not a
        # thing someone notices months later. If this fails, read the
        # per-testset timings printed above: the offender is the one whose
        # time is a large fraction of the total.
        _elapsed = time() - _SUITE_T0
        _lim = SUITE_BUDGET_S * BUDGET_SCALE
        if _elapsed > _lim
            @error("SUITE TIME BUDGET EXCEEDED — find the testset " *
                   "responsible in the per-testset timings above before " *
                   "raising this.",
                   budget_s = _lim, elapsed_s = round(_elapsed; digits = 1))
        end
        @test _elapsed <= _lim
    end

end
