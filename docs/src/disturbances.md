# Disturbances

Three layers: `DisturbanceProfile` (event log) / signals (shape) / disturbance models (model-specific perturbation).

```@docs
AbstractDisturbanceSignal
MealSignal
ExerciseSignal
disturbance_rate
DisturbanceChannel
DisturbanceChannelState
step_disturbance
DisturbanceProfile
meal_rate
```

Meal `carb_mass` in mmol (50 g ≈ 277 mmol); `D_g` in mmol·min⁻¹.

Gaps: standalone gut/exercise disturbance models empty; channel add-vs-override unresolved.
