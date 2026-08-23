# src/control/missing_architectures.jl
#
# DECLARED STUBS for controller architectures, estimation methods and
# methodologies that the literature and comparable tools have and this
# package does not. Same contract as `src/models/missing_models.jl`: a
# named type that refuses, carrying its citation.
#
# Missing architectures and the two methodology gaps:
#   tex/main.tex [TEX:missing-architectures]
#
# ═════════════════════════════════════════════════════════════════════════
# WHERE THIS LIST COMES FROM
#
# Two sources, kept separate because they answer different questions.
#
# THE SURVEY \cite{khodaeiPhysiological2019} is a census of what has been
# TRIED in physiological closed-loop control. Counting its mentions gives a
# rough map of the field's attention: PID (70), MPC (44), adaptive control
# (32), fuzzy logic (15), run-to-run (9), neural/learning (8), sliding mode
# (6), H-infinity (2). This package covers PID, MPC, adaptive control and,
# since 2026-08-09, run-to-run (`src/control/run_to_run.jl`). The rest are
# stubs below.
#
# THE TOOLS \cite{simglucose} and \cite{capponReplayBG2023} show what
# comparable software SHIPS, which is a different and more demanding
# question. Both contribute a methodology gap rather than an algorithm —
# a reinforcement-learning environment and a digital-twin/replay workflow.
#
# ═════════════════════════════════════════════════════════════════════════
# A COUNT OF MENTIONS IS NOT A RANKING OF MERIT
#
# Stated because the list above invites the opposite reading. Fuzzy logic
# appears often in the AP literature largely because MD-Logic reached
# clinical trials, not because fuzzy control is a better answer than MPC.
# Frequency here measures what has been published, and publication in this
# field tracks what reached patients. Treat the counts as evidence about
# the FIELD's attention, never as evidence about what this thesis should
# do — that argument has to be made on its own terms.

"""
    AbstractMissingArchitecture

Supertype for control and estimation approaches named, cited, and
deliberately not implemented. Constructing one throws with its citation.

Shares `missing_model_error` with `src/models/missing_models.jl` so every
refusal in the package reads the same way.
"""
abstract type AbstractMissingArchitecture end

# ── Controller architectures ─────────────────────────────────────────────

"""
    SlidingModeController()

DECLARED STUB — sliding-mode control, surveyed in
\\cite{khodaeiPhysiological2019}.

Attractive here in principle: it is robust to matched uncertainty, which is
exactly the plant-model mismatch the offset-free work ran into. The obstacle
is CHATTERING — the discontinuous switching law that buys the robustness
produces a rapidly switching input, and an insulin pump is a physical device
with a delivery quantum and a slew limit. This package already models both
(`QuantizedDelivery`, `RateLimitedDelivery`), so a sliding-mode controller
here would have to confront that interaction rather than assume a continuous
actuator, which is what makes it interesting rather than routine.

No specific reference is in `refs.bib` for the diabetes application; the
survey is the entry point.
"""
struct SlidingModeController <: AbstractMissingArchitecture
    SlidingModeController() = missing_model_error(
        "SlidingModeController", "surveyed in Khodaei et al.", 2019,
        "khodaeiPhysiological2019",
        "sliding-mode control for glucose regulation",
        "choose a specific formulation from the diabetes literature (none is " *
        "in refs.bib yet) and confront chattering against the quantised, " *
        "rate-limited pump this package already models")
end

"""
    FuzzyLogicController()

DECLARED STUB — fuzzy-logic control, the approach behind MD-Logic and the
third most-discussed in \\cite{khodaeiPhysiological2019}.

ITS PRESENCE IN THE LITERATURE IS CLINICAL, NOT THEORETICAL. Fuzzy control
appears often in artificial-pancreas work because MD-Logic reached
outpatient trials, which is a strong argument for including it as a
COMPARISON ARM and a weak one for preferring it. Its rules encode clinician
heuristics directly, which is genuinely valuable for clinical credibility
and genuinely hard to analyse — there is no stability argument of the kind
the MPC work here rests on.

⚠️ The MD-Logic papers are NOT in `refs.bib` (no `nimri`/`atlas` entry for
the controller itself). Obtain one before implementing.
"""
struct FuzzyLogicController <: AbstractMissingArchitecture
    FuzzyLogicController() = missing_model_error(
        "FuzzyLogicController", "Atlas et al. (MD-Logic)", 2010,
        "atlasMDLogic2010",
        "rule-based fuzzy control encoding clinician heuristics",
        "decide whether MD-Logic enters as a comparison arm; note it admits " *
        "no stability argument of the kind this package's MPC work rests on")
end

"""
    HInfinityController()

DECLARED STUB — H-infinity robust control, surveyed in
\\cite{khodaeiPhysiological2019}.

Would need a `LinearizedModel` and an uncertainty weighting, both of which
this package can supply — `build_linearization` exists and the operating
points are already computed. The missing piece is the weighting itself,
which is a modelling decision about WHERE the uncertainty lives, not a
coding task, and is the same question `InputDisturbance` versus
`OutputDisturbance` poses in the offset-free work.
"""
struct HInfinityController <: AbstractMissingArchitecture
    HInfinityController() = missing_model_error(
        "HInfinityController", "surveyed in Khodaei et al.", 2019,
        "khodaeiPhysiological2019",
        "H-infinity robust control on a linearised model",
        "build_linearization already supplies the plant; the uncertainty " *
        "weighting is a modelling decision about where uncertainty lives, " *
        "the same question the offset-free disturbance class poses")
end

"""
    ReinforcementLearningController()

DECLARED STUB — learning-based control, surveyed in
\\cite{khodaeiPhysiological2019} and the reason \\cite{simglucose} ships an
OpenAI Gym interface.

THE GAP IS THE ENVIRONMENT, NOT THE ALGORITHM. An RL agent is somebody
else's package; what a simulator owes the field is a clean environment
interface — reset, step, observation, reward, termination — so that agents
can be trained against it without knowing anything about glucose. See
`GymEnvironment` below, which is the piece actually worth building here.

A REWARD FUNCTION IS A CLINICAL CLAIM, and this is the part that should give
anyone pause. Choosing one asserts an exchange rate between hypoglycaemia
and hyperglycaemia. This package already refuses to pick a stage cost
silently for exactly that reason, and the Kovatchev risk transform
(`RiskSpaceCost`) is the defensible starting point because its asymmetry is
published rather than invented.
"""
struct ReinforcementLearningController <: AbstractMissingArchitecture
    ReinforcementLearningController() = missing_model_error(
        "ReinforcementLearningController",
        "surveyed in Khodaei et al.; environment in simglucose", 2019,
        "khodaeiPhysiological2019",
        "learning-based glucose control",
        "build the ENVIRONMENT (see GymEnvironment), not the agent; and note " *
        "that choosing a reward asserts an exchange rate between hypo- and " *
        "hyperglycaemia, which RiskSpaceCost at least makes citable")
end

# ── Estimation and identification ────────────────────────────────────────

"""
    ParticleMCMC()

DECLARED STUB — joint state and parameter estimation by particle MCMC.

The rigorous answer to a question this package currently splits in two: the
estimators track states with parameters fixed, and `identifiability` asks
about parameters with states given. `JointStateAugmentation` in
`src/sysid/` is the cheap approximation of doing both (augment the state
vector with parameters and run a filter); particle MCMC is the principled
version and is expensive.

Directly relevant to the dual-control thesis, where the whole point is that
probing improves estimation — a claim that is stronger if the estimator
being improved is not itself an approximation.

⚠️ No specific reference is in `refs.bib` for particle MCMC.
"""
struct ParticleMCMC <: AbstractMissingArchitecture
    ParticleMCMC() = missing_model_error(
        "ParticleMCMC", "no reference selected", 0, "",
        "joint state and parameter estimation by particle MCMC",
        "choose and add a reference (NONE in refs.bib); the cheap " *
        "approximation is JointStateAugmentation, already stubbed in src/sysid/")
end

# ── Methodology and interfaces ───────────────────────────────────────────

"""
    GymEnvironment()

DECLARED STUB — a reset/step/observe/reward environment interface, as
\\cite{simglucose} provides for OpenAI Gym.

THE FEASIBLE AND USEFUL PIECE of the reinforcement-learning gap. This
package already has everything an environment needs: `simulate` runs the
loop, `TickContext` carries the per-tick state, `SensorReading` is an
observation, and the stage costs are candidate rewards. What is missing is
the INVERSION — an interface where an external agent drives the loop one
step at a time rather than the loop driving a controller.

That inversion is a genuine architectural question, not a wrapper: the whole
package is written around `simulate` owning the loop. Doing it properly
probably means exposing the tick as a coroutine or a resumable state
machine, and that decision should be made deliberately rather than
retrofitted.
"""
struct GymEnvironment <: AbstractMissingArchitecture
    GymEnvironment() = missing_model_error(
        "GymEnvironment", "interface as provided by simglucose", 2018,
        "simglucose",
        "a reset/step/observe/reward environment for external agents",
        "requires INVERTING loop ownership — simulate currently owns the " *
        "loop and calls the controller; an environment needs the agent to " *
        "drive. An architectural decision, not a wrapper")
end

"""
    DigitalTwinReplay()

DECLARED STUB — the twin-then-replay methodology of ReplayBG
\\cite{capponReplayBG2023}.

Identify a personalised model from a patient's own data, then simulate an
alternative therapy on that model to ask what would have happened. It is the
most rigorous form of the counterfactual this package's off-policy
evaluation already attempts, and the reason its validity tiers exist.

THE TWINNING HALF IS NOW IMPLEMENTED (`MCMCTwinning`, src/sysid/mcmc.jl),
and so is the replay:
`ope_report` already performs the replay step. Until a twin can be
identified, every OPE result against external data is `:surrogate` — a
statement about a model that was never fitted to that patient — which is
exactly what the tier is there to say out loud.
"""
struct DigitalTwinReplay <: AbstractMissingArchitecture
    DigitalTwinReplay() = missing_model_error(
        "DigitalTwinReplay", "Cappon et al. (ReplayBG)", 2023,
        "capponReplayBG2023",
        "identify a personalised twin, then replay an alternative therapy",
        "both halves now exist -- ope_report replays and MCMCTwinning " *
        "identifies -- but nothing WIRES them into one workflow that takes " *
        "a patient record and returns a twin-backed counterfactual. That " *
        "orchestration is what remains")
end

"""
    PublishedVirtualCohort()

DECLARED STUB — the standard 30-subject virtual population (10 adolescents,
10 adults, 10 children) distributed with the UVA/Padova simulator and
shipped by \\cite{simglucose}.

This package generates cohorts from parameter distributions
(`HovorkaWilinskaCohort`) rather than reproducing a published population,
and `BootstrapCohort` refuses precisely because it has no fitted vectors.
A published cohort is what makes results COMPARABLE ACROSS PAPERS — the
same thirty subjects everyone else reports on.

⚠️ LICENSING MUST BE CHECKED FIRST. The parameter sets are distributed with
the T1DMS simulator and their redistribution terms are not obviously
permissive, whatever the licence of any code that reads them.
"""
struct PublishedVirtualCohort <: AbstractMissingArchitecture
    PublishedVirtualCohort() = missing_model_error(
        "PublishedVirtualCohort", "UVA/Padova population, shipped by simglucose",
        2018, "simglucose",
        "the standard 30-subject virtual population",
        "CHECK LICENSING FIRST — the parameter sets ship with T1DMS and their " *
        "redistribution terms are not obviously permissive. Would make " *
        "results comparable across papers and give BootstrapCohort real vectors")
end
