# Competitive gap analysis — summary

Compared 2026-08-09 against LoopInsighT1, Zhou 2022, Schmitzer 2021. Finding: **their patient modelling ahead; our estimation/control architecture ahead.**

| Gap | Severity | Note |
|---|---|---|
| No clinical baseline controller (basal-bolus/`oref0`) | **most damaging** | ACC first question: "compared to what?" Basal-bolus is small (hours); `oref0` is scoped sub-project needing reference test vectors. |
| No meal announcement | high | Real AID is hybrid closed-loop; need controller-visible channel distinct from plant disturbance. |
| No physical activity model | high | `ExerciseSignal` exists but no model consumes it. Implement Jacobs/Deichmann or make it refuse. |
| Time-varying parameters | high | Circadian sensitivity; largest architectural gap. |
| Fault injection narrow | medium | Need generalized `{truncate, hold, offset}` on any signal + actuator `delivery_fault`; cite FDA MAUDE. |
| No validation vs real trajectories | medium | OhioT1DM ingested but no study; declare limitation + protocol in `.tex`. Use OPE `:surrogate` vocabulary. |
| No reference-implementation verification | method | Use reference project's own unit tests as oracle (Schmitzer method). |
| No insulin-on-board | medium | Needed for basal-bolus/`oref0` safety. |
| Speed | advantage | Baked path ~5×10⁵× real time; already fast enough. |

**Status 2026-08-09 — done:** basal-bolus+IOB, meal announcement (`MealAnnouncement`/`AnnouncementProfile`), fault taxonomy generalised + actuator slot wired, exercise now refuses. **Not done:** PA model, time-varying params, real-trajectory validation, `oref0`.

**What we have they don't:** composable controllers/estimators, real estimator layer (MHE constraints, NEES), OPE tiers, dual control, registry-driven API.
