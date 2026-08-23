# src/dual_control/oed_fim.jl
#
# Fisher Information Matrix / optimal experiment design — NOT an
# estimator (corrected from an earlier draft that misplaced it under
# estimation/). Used at library-design time to decide which probing
# waveforms belong in the Pareto-frontier library, via FIM computed from
# sensitivity equations and OED criteria (D/A/E-optimal), and to justify
# persistency-of-excitation for candidate probes.
#
# CONNECTION to model capability traits (is_simulator_capable/
# is_design_capable — see InsulinGlucoseControl.jl): an identifiability/
# OED analysis is only meaningful against a model that COULD be
# identified — i.e. one where is_design_capable(model) is true, not
# necessarily the same model used with is_simulator_capable for ground
# truth in a given run (though a dual-role model like Hovorka can serve
# both at once). FIMTracker below is expected to assert this the same way
# validate_qr_dims does for estimator configs (src/estimation/estimator_common.jl).
#
# IMPLEMENTED (2026-08-03): sensitivity_rollout / fisher_information /
# d_optimality / a_optimality, consumed by FisherInformationReward in
# minmax_selection.jl. This is the consumer the baked `Jp!` was justified
# by — see gen/generate.jl.
#
# NOT implemented: the FIMTracker sketched below, i.e. information
# ACCUMULATED across a run rather than evaluated per candidate probe. That
# is what library-design-time OED would need.
#
# struct FIMTracker{M<:AbstractModel}
#     model::M   # assert_design_capable(model) at construction
#     ...
# end

# ── LITERATURE (canonical sources for the manual refactor) ───────────
#   [@lyTutorial2017]         tutorial on Fisher information — the
#                             cleanest statement of the object this
#                             module computes
#   [@chalonerBayesian1995]   Bayesian experimental design review; the
#                             standard survey of the design criteria
#                             (D-, A-, E-optimality) a Pareto frontier
#                             over waveforms would be built from.
#   [@engellOptimal2023]      from optimal design of experiment to SAFE
#                             system identification — the closest prior
#                             art to this project's safety framing, and
#                             flagged earlier as a novelty threat worth
#                             reading in full
#   [@balsa-cantoCOMPUTATIONAL2009]  computational procedures for optimal
#                             model identification
#
# IDENTIFIABILITY — this gates the whole point-estimate-vs-envelope rule:
#   [@Parameter], [@Parametera]  structural/practical identifiability of
#                             nonlinear systems. WARNING: both citekeys
#                             are auto-generated junk from entries missing
#                             author/year. Fix the metadata in Zotero
#                             before citing — these will be cited often.
#
# NOT YET IN refs.bib:
#   A classical OED text (Fedorov; Pukelsheim; or Atkinson & Donev).
#   There are nine applied OED entries but no classical foundation.
# ═════════════════════════════════════════════════════════════════════
# IMPLEMENTATION
# ═════════════════════════════════════════════════════════════════════
#
# This is the consumer the baked `Jp!` was justified by. `gen/generate.jl`
# bakes ∂f/∂θ over ALL parameters with the stated reason that "oed_fim.jl
# needs these sensitivities to build a FIM, and without them OED drags the
# whole symbolic stack back into the runtime". That consumer now exists.

# Sensitivity propagation, FIM and the D-optimality ridge are derived in
# tex/main.tex [TEX:fim]
"""
    sensitivity_rollout(model, x0, u, d, t0, dt, pidx) -> Matrix{Float64}

Propagates the state sensitivity `S = ∂x/∂θ` over a control sequence and
returns its value at the end of the horizon.

`Ṡ = A·S + ∂f/∂θ`, integrated with the same fixed step the rollout uses.
`A` comes from the baked `J!` and `∂f/∂θ` from the baked `Jp!`, so this
needs no symbolic machinery at run time — which is the whole reason those
are generated.

`S` starts at zero: the initial state is taken as known, so all
sensitivity accumulates from the dynamics over the horizon. That is the
standard local assumption and it is an assumption — a parameter the
initial condition already depends on would need `S₀ ≠ 0`.

Euler on `S` while the state itself advances by RK4. Deliberate and worth
knowing: the sensitivity is a first-order quantity used only to RANK
candidate probes against each other, and matching the state integrator
would cost four Jacobian evaluations per step for a ranking that is
unlikely to reorder.
"""
function sensitivity_rollout(model::AbstractModel, x0::Vector{Float64},
                              u::AbstractVector{<:Real}, d::AbstractVector{<:Real},
                              t0::Real, dt::Real, pidx::Vector{Int})
    n = length(x0); np = length(pidx)
    S = zeros(n, np)
    x = copy(x0); tk = float(t0)
    ubuf = zeros(length(control_input_names(model)))
    for k in eachindex(u)
        ubuf[1] = u[k]
        A = Matrix{Float64}(linearize_model(model, x, ubuf, d, tk))
        Jp = Matrix{Float64}(parameter_jacobian(model, x, ubuf, d, tk))[:, pidx]
        S .+= dt .* (A * S .+ Jp)
        x = advance(model, x, ubuf, d, tk, dt)
        tk += dt
    end
    return S
end

# Cramer-Rao reading of F, the three-step construction, and why
# D-optimality is the default (invariance under reparameterisation, which
# A- and E-optimality lack):  tex/main.tex \S Fisher information [TEX:fim]
# Model-based DoE for physiological parameters: galvaninOptimal2009,
# galvaninUse2013 (with CGM specifically), galvaninOnline2009 (online
# redesign — closest relative of the dual-control loop),
# galvaninBackoff2010 (design computed from uncertain parameters),
# geremiaReview2026 (review), oshimaTargeted2024 (targeted excitation).
"""
    fisher_information(model, x0, u, d, t0, dt, pidx, H, Rinv) -> Matrix{Float64}

`FIM = Σ_k Sₖᵀ Hᵀ R⁻¹ H Sₖ` over the horizon — the information a
measurement sequence carries about the selected parameters.

`H` is the measurement Jacobian (∂y/∂x) and `Rinv` the inverse measurement
noise covariance. Both are treated as CONSTANT over the horizon, which is
exact for a linear observable — every glucose observable here is a state or
a state over a volume — and approximate otherwise.

A ridge is added before any determinant is taken; see `d_optimality`.
"""
function fisher_information(model::AbstractModel, x0::Vector{Float64},
                             u::AbstractVector{<:Real}, d::AbstractVector{<:Real},
                             t0::Real, dt::Real, pidx::Vector{Int},
                             H::Matrix{Float64}, Rinv::Matrix{Float64})
    S = sensitivity_rollout(model, x0, u, d, t0, dt, pidx)
    M = S' * H' * Rinv * H * S
    return Matrix(Symmetric(M))
end

"""
    d_optimality(F; ridge = 1e-9) -> Float64

`log det(F + ridge·I)` — the D-optimal experiment-design criterion, and the
one worth defaulting to: it is invariant to reparameterization of the
selected parameters, which A- and E-optimality are not.

The ridge is not cosmetic. `F` is routinely singular here — a probe that
excites nothing about a parameter contributes a zero row — and `logdet` of
a singular matrix is `-Inf`, which would make every uninformative probe
score identically and flatten the comparison the criterion exists to make.
"""
d_optimality(F::AbstractMatrix; ridge::Real = 1e-9) =
    logdet(Symmetric(Matrix(F) + ridge * LinearAlgebra.I))

"""
    a_optimality(F; ridge = 1e-9) -> Float64

`-tr(F⁻¹)`, negated so larger is better like `d_optimality`. Offered
because A-optimality minimizes average parameter variance, which is
sometimes the more natural statement — but it IS reparameterization
dependent, so a comparison made under it is a comparison in the units the
parameters happen to be expressed in.
"""
a_optimality(F::AbstractMatrix; ridge::Real = 1e-9) =
    -tr(inv(Symmetric(Matrix(F) + ridge * LinearAlgebra.I)))
