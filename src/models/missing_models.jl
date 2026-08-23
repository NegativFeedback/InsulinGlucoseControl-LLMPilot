# src/models/missing_models.jl
#
# DECLARED STUBS for models this package does not implement, each naming
# its paper of origin.
#
# What competing simulators have and this package does not:
#   tex/main.tex [TEX:missing-models]
#
# ═════════════════════════════════════════════════════════════════════════
# WHY ABSENT MODELS GET TYPES AT ALL
#
# A gap recorded only in prose is a gap nobody trips over. These constructors
# exist so that a caller who reaches for a model this package does not have
# gets a NAMED REFUSAL carrying the citation they need, instead of an
# `UndefVarError` that says only that a symbol is missing. The same reasoning
# that makes `SmoothingArrival` and `InputDisturbance` declared stubs rather
# than silent omissions applies here.
#
# Every one is drawn from `docs/design/competitive_gap_analysis.md`, which
# compared this package against LoopInsighT1 \cite{loopinsight1}, the UVA
# testbed of \cite{zhouDesign2022}, and \cite{schmitzerEfficient2021}.
#
# ═════════════════════════════════════════════════════════════════════════
# THE PROVENANCE RULE THESE STUBS EXIST TO PROTECT
#
# This package distinguishes FAITHFUL reproductions of published models from
# MODIFIED or EXTENDED variants, and that distinction is only worth
# anything if a model is transcribed from its source rather than
# reconstructed from memory of it. Every stub below therefore refuses and
# names the paper, rather than shipping plausible dynamics under a citation
# the code does not actually implement. Plausible-but-invented physics
# wearing a real reference is the worst outcome available here: it would
# survive review precisely because it looks sourced.

"""
    AbstractMissingModel

Supertype for models named, cited, and deliberately not implemented.

Constructing one throws, with the citation in the message. See the file
header for why an absent model is given a type instead of being left as a
line in a document.
"""
abstract type AbstractMissingModel end

"""
    missing_model_error(name, authors, year, bibkey, what, why)

The refusal every stub here raises. Centralised so each message carries the
same four things: what the model is, who published it, where the reference
lives, and what implementing it would require.
"""
function missing_model_error(name, authors, year, bibkey, what, why)
    throw(ArgumentError(
        "$name is a DECLARED STUB and is not implemented.\n" *
        "  Model:    $what\n" *
        "  Source:   $authors ($year)" *
        (isempty(bibkey) ? "  — NOT IN docs/src/refs.bib; add it before citing" :
                           "  [$bibkey]") * "\n" *
        "  To fill:  $why\n" *
        "  Rationale: this package separates faithful reproductions from " *
        "extended variants. Shipping reconstructed dynamics under a real " *
        "citation would defeat that distinction, so it refuses instead."))
end

"""
    VisentinCircadianModel()

DECLARED STUB — UVA/Padova with intra-day (circadian) variability of
insulin sensitivity, Visentin et al. \\cite{visentinUVA2018d}.

TIME-VARYING PARAMETERS ARE THE BLOCKER, not the equations. This package
fixes `patient_params` at model construction and the baked artifact path
assumes that, so a parameter that varies over the day cannot be expressed
at all. That is recorded as the largest architectural gap in
this package; this model is the concrete thing it prevents.

Circadian insulin-sensitivity variation is also the most defensible target
for the estimation half of the thesis — it is a real, published,
slowly-varying quantity that a state estimator could track, as opposed to
a parameter invented to have something to estimate.
"""
struct VisentinCircadianModel <: AbstractMissingModel
    VisentinCircadianModel() = missing_model_error(
        "VisentinCircadianModel", "Visentin et al.", 2018, "visentinUVA2018d",
        "UVA/Padova with circadian variation of insulin sensitivity",
        "time-varying patient_params, which the model contract and the baked " *
        "artifact path do not currently support")
end

"""
    RoyParkerExerciseModel()

DECLARED STUB — exercise effects on plasma glucose and insulin,
Roy & Parker \\cite{royDynamic2007}.

**The reference IS in `docs/src/refs.bib`, and the paper is the one
LoopInsighT1 implements.** This is therefore the cheapest of the three
physical-activity options to fill: the equations are published, the
citation exists, and no architectural change is needed — exercise enters as
an additional input, which the disturbance-channel machinery already
supports.

It would be an `:extended` variant, never a modification of the faithful
Hovorka.
"""
struct RoyParkerExerciseModel <: AbstractMissingModel
    RoyParkerExerciseModel() = missing_model_error(
        "RoyParkerExerciseModel", "Roy and Parker", 2007, "royDynamic2007",
        "exercise effects on plasma glucose and insulin dynamics",
        "transcribe the published equations as an :extended variant; the " *
        "reference is already in refs.bib and no architectural change is needed")
end

"""
    JacobsExerciseModel()

DECLARED STUB — the Cambridge model extended with physical activity,
attributed to Jacobs and co-workers (2015).

⚠️ **THE PAPER OF ORIGIN IS NOT IN `docs/src/refs.bib`.** The only Jacobs
entry present is a 2018 outpatient trial of exercise-adaptive closed-loop
systems, which is a clinical study and not the model. The 2015 modelling
paper is also not on this machine — Zotero holds Deichmann & Kaltenbach
(2023), Paoletti (2017), Romeres (2021), Holloszy (2005) and Henriksen
(2002), none of which is it.

This is the one stub here that CANNOT be filled from what is available.
Supplying the source is a prerequisite, and until then
`RoyParkerExerciseModel` and `DeichmannExerciseModel` are the alternative
routes. The Jacobs reference (`jacobsIncorporating2015`) is now in
`refs.bib`, so what remains is transcription, not sourcing.
"""
struct JacobsExerciseModel <: AbstractMissingModel
    JacobsExerciseModel() = missing_model_error(
        "JacobsExerciseModel", "Jacobs et al.", 2015, "jacobsIncorporating2015",
        "the Cambridge/Hovorka model extended with physical activity",
        "transcribe the exercise-detection and glucose-response terms; the " *
        "reference is now present, so this is implementation work rather " *
        "than a sourcing gap. RoyParkerExerciseModel and " *
        "DeichmannExerciseModel remain the alternative routes")
end

"""
    DeichmannExerciseModel()

DECLARED STUB — prolonged post-exercise changes in insulin requirement,
Deichmann & Kaltenbach \\cite{deichmannModel2023}.

The reference is in `refs.bib` and the PDF is in Zotero, so this is
fillable. It models the PROLONGED tail of exercise — insulin sensitivity
elevated for many hours afterwards — which is a different and arguably more
control-relevant phenomenon than the acute effect Roy-Parker captures.

Implementing both and comparing would be a legitimate small contribution in
itself; they are not substitutes.
"""
struct DeichmannExerciseModel <: AbstractMissingModel
    DeichmannExerciseModel() = missing_model_error(
        "DeichmannExerciseModel", "Deichmann and Kaltenbach", 2023,
        "deichmannModel2023",
        "prolonged post-exercise changes in insulin requirement",
        "transcribe from the paper as an :extended variant; reference and " *
        "PDF are both available")
end

"""
    KanderianMVPModel()

DECLARED STUB — the Medtronic Virtual Patient model,
Kanderian et al. \\cite{kanderianIdentification2009}.

This is the model underneath the Glucosym simulator \\cite{glucosym} that
\\cite{zhouDesign2022} used, with parameters identified from ten adults with
type 1 diabetes. Its interest here is NOT that it is another glucose model —
it is that its parameters were fitted to real individuals, which is
precisely the provenance this package's synthetic cohorts lack
(`BootstrapCohort` refuses for exactly that reason).

The reference is present; the fitted parameter values are in the source
publication and would need transcribing per patient.
"""
struct KanderianMVPModel <: AbstractMissingModel
    KanderianMVPModel() = missing_model_error(
        "KanderianMVPModel", "Kanderian et al.", 2009,
        "kanderianIdentification2009",
        "the Medtronic Virtual Patient model, identified from real subjects",
        "transcribe the equations and the per-subject fitted parameters; " *
        "would also give BootstrapCohort the fitted vectors it currently " *
        "refuses without")
end

"""
    UVAPadovaFullModel()

DECLARED STUB — the complete UVA/Padova T1DMS model,
Dalla Man et al. / Visentin et al. \\cite{visentinUniversity2014}.

`baked_uva_padova` in this package is a STRUCTURAL APPROXIMATION and is
registered with `fidelity = :approximate` for that reason. The full model
is the FDA-accepted simulator both \\cite{zhouDesign2022} and
\\cite{loopinsight1} integrate, and the difference matters for any claim
that transfers to regulatory discussion.

Filling this is a transcription job of substantial size, and the licensing
of the commercial T1DMS distribution should be checked before using
anything other than the published equations.
"""
struct UVAPadovaFullModel <: AbstractMissingModel
    UVAPadovaFullModel() = missing_model_error(
        "UVAPadovaFullModel", "Dalla Man, Visentin et al.", 2014,
        "visentinUniversity2014",
        "the complete UVA/Padova T1DMS model, not the structural approximation",
        "transcribe from the published equations; check the licensing of the " *
        "commercial distribution before using anything else")
end

"""
    OpenAPSController()

DECLARED STUB — the OpenAPS reference algorithm `oref0` \\cite{openaps}.

Two of the three surveyed simulators implement it, and it is the arm a
reviewer will treat as state of the art, because it is what the
do-it-yourself community actually runs.

THE ACCEPTANCE CRITERION COMES FIRST. \\cite{schmitzerEfficient2021}
re-implemented AndroidAPS and verified it against the reference project's
OWN unit tests before trusting it. Reproducing `oref0` credibly means
porting those test vectors first and implementing against them — otherwise
the result can only ever be labelled `:approximate`, and a reader familiar
with `oref0` may reasonably dispute its behaviour.

`BasalBolusController` is the implemented baseline and covers standard
care; this covers automated insulin delivery, which is a different claim.
"""
struct OpenAPSController <: AbstractMissingModel
    OpenAPSController() = missing_model_error(
        "OpenAPSController", "The OpenAPS Community", 2016, "openaps",
        "the oref0 reference automated-insulin-delivery algorithm",
        "port the reference project's own test vectors FIRST and implement " *
        "against them (the method of schmitzerEfficient2021); without them " *
        "the result cannot be labelled :faithful")
end
