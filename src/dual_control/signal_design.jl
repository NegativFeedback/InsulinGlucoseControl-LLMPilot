# src/dual_control/signal_design.jl
#
# INPUT DESIGN FOR STATE ESTIMATION: which signal, injected into a
# nonlinear state-space model, most improves what a chosen output tells you
# about chosen states.
#
# ═════════════════════════════════════════════════════════════════════════
# WHY THIS IS NOT `oed_fim.jl`
#
# `oed_fim.jl` answers the PARAMETER question. Its `sensitivity_rollout`
# propagates `S = ∂x/∂θ` from `S₀ = 0`, and says so explicitly: "the initial
# state is taken as known, so all sensitivity accumulates from the
# dynamics". That is right for identifying θ and wrong for estimating x.
#
# This file answers the STATE question, and the whole difference is one
# initial condition:
#
#       ∂x(t)/∂x₀ = Φ(t),      Φ(0) = I          (this file)
#       ∂x(t)/∂θ  = S(t),      S(0) = 0          (oed_fim.jl)
#
# Φ is the state transition matrix of the linearisation along the
# trajectory, and the information a measurement record carries about the
# initial state is the noise-weighted observability Gramian built from it.
# The two are complementary, not competing: identify θ offline, estimate x
# online, and probe for whichever you currently lack.
#
# This is the distinction the thesis rests on. Dual control here means
# probing to improve STATE estimation \cite{heirungDual2017}, not probing
# to identify parameters — a separation \cite{mesbahStochastic2016} surveys
# and one that gets conflated constantly.
#
# ═════════════════════════════════════════════════════════════════════════
# THE OBJECT BEING MAXIMISED
#
# For a system ẋ = f(x,u,d), y = h(x) + v, v ~ N(0,R), linearised along the
# trajectory a candidate input produces:
#
#       M(u) = Σ_k Φ_kᵀ H_kᵀ R⁻¹ H_k Φ_k
#
# `M` is the Fisher information about x₀ carried by the whole measurement
# record, and equivalently the discrete-time empirical observability
# Gramian weighted by measurement precision \cite{lallSubspace2002}. Its
# null space is exactly the set of initial-state perturbations no
# measurement can reveal — the classical unobservable subspace
# \cite{hermannKrenerNonlinear1977} — and its small eigenvalues are the
# directions that are observable in principle and useless in practice
# (Krener & Ide, "Measures of unobservability", CDC 2009; NOT in refs.bib).
#
# NONLINEAR SYSTEMS MAKE M DEPEND ON u. That dependence is the entire
# reason input design exists: for a linear system the Gramian is fixed by
# (A,C) and no input changes what is observable, while for a nonlinear one
# the input steers the trajectory through regions of differing sensitivity.
# So "what should I inject" is a real question here and a vacuous one for
# LTI plants.
#
# ═════════════════════════════════════════════════════════════════════════
# ASKING ABOUT PARTICULAR STATES: THE SCHUR COMPLEMENT
#
# The naive move — take the submatrix `M[idx, idx]` — is WRONG, and wrong
# in the optimistic direction. It reports the information about the target
# states as though every other state were known exactly. The other states
# must be estimated from the same record, and uncertainty in them leaks
# into the targets through their correlation.
#
# The correct quantity marginalises the nuisance states:
#
#       M_target = M_ss − M_sn · M_nn⁻¹ · M_ns
#
# the Schur complement of the nuisance block. This is Ds-optimality in the
# experiment-design literature (Pukelsheim, *Optimal Design of
# Experiments*, 1993, §2.14; Fedorov, *Theory of Optimal Experiments*,
# 1972 — neither in refs.bib), and it is the difference between "how well
# could I know Q1 if I already knew everything else" and "how well can I
# know Q1 given that I must infer the rest too".
#
# The gap is not academic. On a model whose states are strongly coupled
# through a single glucose measurement, the submatrix can overstate
# available information by orders of magnitude.
#
# ═════════════════════════════════════════════════════════════════════════
# SCALING IS NOT OPTIONAL
#
# Hovorka's states span `Q1 ~ 1e2` to `x1 ~ 1e-3`. An unscaled Gramian is
# dominated entirely by the large-magnitude coordinates, and `det` or
# `λ_min` over it measures units rather than information. Every routine
# here works in coordinates scaled by `state_scales`, i.e. on
#
#       M̃ = D · M · D,        D = diag(state_scales)
#
# which makes a criterion dimensionless and comparable across models. This
# is the same hazard that produced isotropic-covariance failures elsewhere
# in this package four separate times.

# ═════════════════════════════════════════════════════════════════════════
# MEASURED 2026-08-15: THE CRITERION IS NOT THE PAYOFF
#
# The criterion below predicts information gain from a LINEARISED Gramian.
# A direct closed-loop check on Hovorka found the predicted gain does not
# reach the filter:
#
#     delivered u differs by      4.80
#     true state x differs by    79.03
#     estimate  x̂ differs by     79.03   <- the SAME
#     estimation error differs by 9.5e-07
#     x3 RMSE 0.0048759 -> 0.0048757     (0.004%, not the predicted 7x)
#
# The reason is structural, not a bug. When the input is KNOWN to the
# estimator the error dynamics are `ė = (A − KC)e`, in which `u` does not
# appear: a probe moves the truth and the estimate together and cancels out
# of the error to first order. This is standard for linear systems and is
# why input design for STATE estimation is a fundamentally different
# proposition from input design for PARAMETER estimation, where the input
# enters the sensitivity directly.
#
# WHAT REMAINS. Gain can only come from NONLINEARITY — `u` steering the
# trajectory into regions where `A(x)` differs, changing what the same
# measurement reveals. That is real but second order, and near an operating
# point over a short horizon it is small. Expect the payoff to grow with
# horizon, with excursion size, and with how nonlinear the model is in the
# region visited; expect it to vanish as the plant approaches LTI.
#
# So this machinery is worth having and its criterion should NOT be read as
# a predicted RMSE reduction. Validate any design against a filter before
# claiming a gain — `e_optimality` ratios and estimator RMSE ratios were
# measured here to differ by three orders of magnitude.

# ─────────────────────────────────────────────────────────────────────────
# SIGNAL FAMILIES
#
# A probe is a PARAMETERISED family, not a free vector. Optimising an
# unconstrained sample-by-sample input is both ill-posed (the horizon has
# more samples than the data can support) and unimplementable (a pump
# delivers rate-limited, quantised, non-negative boluses). Parameterising
# reduces the search to a handful of physically meaningful numbers and
# makes the result something hardware can actually emit — the argument
# \cite{marafiotiPersistently2014} makes for persistently exciting inputs
# under constraints, and \cite{fengConstrained1996} for constrained
# excitation generally.

"""
    AbstractProbeSignal

A parameterised input waveform. Implementations provide `render(sig, t)`,
`probe_params(sig)` and `with_params(sig, θ)`, which together let an
optimiser search the family without knowing its shape.
"""
abstract type AbstractProbeSignal end

"""
    render(sig::AbstractProbeSignal, t) -> Float64

The signal's value at time `t` (minutes), BEFORE constraint projection.
"""
function render end

"""
    probe_params(sig) -> Vector{Float64}

The searchable parameters of a signal family. Kept separate from the struct
fields so a family can hold fixed metadata (a frequency grid, a register
length) that the optimiser must not touch.
"""
function probe_params end

"""
    with_params(sig, θ) -> AbstractProbeSignal

Rebuild `sig` from a parameter vector produced by `probe_params`.

THROWS on an infeasible parameterisation rather than clamping. Clamping
would create a flat region the optimiser can wander inside while reporting
a feasible-looking result; `design_probe` catches the throw and scores the
candidate `Inf`, which steers the simplex away instead.

(Its own docstring, not shared with `probe_params`: a single docstring над
two `function ... end` declarations attaches only to the first, leaving the
second undocumented — which Aqua flags.)
"""
function with_params end

"""
    MultisineSignal(freqs, amps, phases; offset = 0.0)

Sum of sinusoids on a fixed frequency grid: `offset + Σ aᵢ sin(2π fᵢ t + φᵢ)`.

# WHY MULTISINE FIRST

It is the workhorse of frequency-domain identification (Pintelon &
Schoukens, *System Identification: A Frequency Domain Approach*, 2012 —
not in refs.bib): the excited frequencies are exactly the ones you choose,
the power at every other frequency is zero, and the crest factor can be
made small so a large amount of energy fits under a hard amplitude bound.

`schroeder_phases` supplies the classical low-crest-factor phasing
(Schroeder, IEEE Trans. Inf. Theory 1970; not in refs.bib). Under an
amplitude constraint — which a pump always has — crest factor is the
binding consideration, because it decides how much excitation energy
survives clipping.

FREQUENCIES ARE FIXED, AMPLITUDES AND PHASES ARE SEARCHED. Optimising the
grid too makes the problem multimodal for little gain; the informative
band is set by the model's time constants, which are known.
"""
struct MultisineSignal <: AbstractProbeSignal
    freqs::Vector{Float64}      # cycles per minute
    amps::Vector{Float64}
    phases::Vector{Float64}
    offset::Float64
end

MultisineSignal(freqs::AbstractVector{<:Real}, amps::AbstractVector{<:Real},
                phases::AbstractVector{<:Real}; offset::Real = 0.0) =
    MultisineSignal(collect(float.(freqs)), collect(float.(amps)),
                    collect(float.(phases)), Float64(offset))

"""
    schroeder_phases(n) -> Vector{Float64}

Schroeder phasing `φₖ = -π k (k-1) / n` for an `n`-tone multisine, which
drives the crest factor toward its theoretical floor instead of the ~√(2n)
a random or zero phasing gives.
"""
schroeder_phases(n::Int) = [-π * k * (k - 1) / n for k in 1:n]

render(s::MultisineSignal, t::Real) =
    s.offset + sum(s.amps[i] * sin(2π * s.freqs[i] * t + s.phases[i])
                   for i in eachindex(s.freqs); init = 0.0)

probe_params(s::MultisineSignal) = vcat(s.amps, s.phases)
function with_params(s::MultisineSignal, θ::AbstractVector{<:Real})
    n = length(s.freqs)
    length(θ) == 2n || throw(DimensionMismatch(
        "MultisineSignal with $n tones needs $(2n) parameters, got $(length(θ))"))
    return MultisineSignal(s.freqs, θ[1:n], θ[n+1:2n], s.offset)
end

"""
    log_frequency_grid(n, t_fast, t_slow) -> Vector{Float64}

`n` frequencies spaced logarithmically across the band set by the model's
fastest and slowest time constants, in cycles per minute.

BAND FROM THE DYNAMICS, NOT FROM TASTE. Exciting far above the fastest
pole spends amplitude the plant filters out; far below the slowest, the
probe looks like a constant offset and carries no information the steady
state does not already give.
"""
log_frequency_grid(n::Int, t_fast::Real, t_slow::Real) =
    [1 / T for T in exp10.(range(log10(float(t_fast)), log10(float(t_slow)); length = n))]

"""
    model_time_constants(model, x, u, d; t = 0.0) -> (t_fast, t_slow)

Fastest and slowest time constants from the eigenvalues of the local
Jacobian, in minutes. Non-oscillatory, purely-integrating and unstable
modes are skipped: `1/|Re λ|` is meaningless for `Re λ ≈ 0`.
"""
function model_time_constants(model::AbstractModel, x::AbstractVector{<:Real},
                               u::AbstractVector{<:Real}, d::AbstractVector{<:Real};
                               t::Real = 0.0, floor_min::Real = 1.0,
                               ceil_min::Real = 1440.0)
    A = Matrix{Float64}(linearize_model(model, collect(float.(x)),
                                        collect(float.(u)), collect(float.(d)), float(t)))
    τ = Float64[]
    for λ in eigvals(A)
        r = abs(real(λ))
        r > 1e-9 && push!(τ, 1 / r)
    end
    isempty(τ) && return (float(floor_min), float(ceil_min))
    return (clamp(minimum(τ), floor_min, ceil_min),
            clamp(maximum(τ), floor_min, ceil_min))
end

"""
    PRBSSignal(n_bits, clock_min, amplitude; offset = 0.0, seed = 1)

Pseudo-random binary sequence held for `clock_min` minutes per bit.

Binary by construction, which is what makes it attractive under a hard
amplitude bound: it spends every sample at an extreme, so its crest factor
is 1 and it delivers the most energy any bounded signal can. The cost is a
`sinc²` power spectrum — energy leaks across the band rather than
concentrating where you asked — so it is the robust choice when the
informative band is uncertain and the wrong one when it is known.

`clock_min` sets the spectral corner and is the parameter that matters;
`n_bits` sets the repetition period (`2ⁿ − 1` bits), which should exceed
the horizon or the probe repeats itself and stops adding information.
"""
struct PRBSSignal <: AbstractProbeSignal
    bits::Vector{Bool}
    clock_min::Float64
    amplitude::Float64
    offset::Float64
end

function PRBSSignal(n_bits::Int, clock_min::Real, amplitude::Real;
                    offset::Real = 0.0, seed::Integer = 1)
    2 <= n_bits <= 24 || throw(ArgumentError(
        "n_bits must be in 2:24, got $n_bits"))
    # Maximal-length LFSR taps (Xilinx application note 052 tap tables).
    taps = Dict(2=>(2,1), 3=>(3,2), 4=>(4,3), 5=>(5,3), 6=>(6,5), 7=>(7,6),
                8=>(8,6), 9=>(9,5), 10=>(10,7), 11=>(11,9), 12=>(12,6),
                13=>(13,4), 14=>(14,5), 15=>(15,14), 16=>(16,15), 17=>(17,14),
                18=>(18,11), 19=>(19,6), 20=>(20,17), 21=>(21,19), 22=>(22,21),
                23=>(23,18), 24=>(24,23))
    a, b = taps[n_bits]
    reg = falses(n_bits)
    rng = MersenneTwister(UInt32(seed))
    for i in 1:n_bits; reg[i] = rand(rng, Bool); end
    any(reg) || (reg[1] = true)        # all-zero is a fixed point
    out = Bool[]
    for _ in 1:(2^n_bits - 1)
        push!(out, reg[end])
        fb = reg[a] ⊻ reg[b]
        reg = vcat(fb, reg[1:end-1])
    end
    return PRBSSignal(out, Float64(clock_min), Float64(amplitude), Float64(offset))
end

function render(s::PRBSSignal, t::Real)
    # `mod`, NOT `%`. A negative argument makes `%` return a negative
    # remainder and the index goes out of range on the low side; `mod`
    # wraps into 0:n-1 for any sign. Reached in practice because the
    # optimiser explores negative `clock_min` before `with_params` rejects
    # it, and a BoundsError there aborts a whole library generation rather
    # than costing one candidate.
    s.clock_min > 0 || return s.offset
    idx = mod(floor(Int, float(t) / s.clock_min), length(s.bits)) + 1
    return s.offset + (s.bits[idx] ? s.amplitude : -s.amplitude)
end

probe_params(s::PRBSSignal) = [s.clock_min, s.amplitude]
function with_params(s::PRBSSignal, θ::AbstractVector{<:Real})
    # REJECT rather than clamp. `design_probe`'s objective catches this and
    # scores the candidate `Inf`, which steers the simplex away; clamping
    # would instead create a flat region the optimiser can wander inside
    # while reporting a feasible-looking result.
    θ[1] > 0 || throw(ArgumentError("PRBS clock period must be > 0, got $(θ[1])"))
    return PRBSSignal(s.bits, θ[1], θ[2], s.offset)
end

"""
    ChirpSignal(f0, f1, amplitude, duration; offset = 0.0)

Linear frequency sweep from `f0` to `f1` over `duration` minutes.

Sweeps the band instead of choosing points in it, which is the right probe
when you do not yet know where the informative frequencies are — the
exploratory counterpart to a multisine. Its instantaneous frequency is
`f0 + (f1−f0)·t/T`, so the phase is quadratic.
"""
struct ChirpSignal <: AbstractProbeSignal
    f0::Float64
    f1::Float64
    amplitude::Float64
    duration::Float64
    offset::Float64
end

ChirpSignal(f0::Real, f1::Real, amplitude::Real, duration::Real; offset::Real = 0.0) =
    ChirpSignal(Float64(f0), Float64(f1), Float64(amplitude),
                Float64(duration), Float64(offset))

function render(s::ChirpSignal, t::Real)
    s.duration > 0 || return s.offset
    tt = mod(float(t), s.duration)
    k = (s.f1 - s.f0) / s.duration
    return s.offset + s.amplitude * sin(2π * (s.f0 * tt + 0.5 * k * tt^2))
end

probe_params(s::ChirpSignal) = [s.f0, s.f1, s.amplitude]
function with_params(s::ChirpSignal, θ::AbstractVector{<:Real})
    (θ[1] >= 0 && θ[2] >= 0) || throw(ArgumentError(
        "chirp frequencies must be non-negative, got ($(θ[1]), $(θ[2]))"))
    return ChirpSignal(θ[1], θ[2], θ[3], s.duration, s.offset)
end

"""
    PulseTrainSignal(period, width, amplitude; offset = 0.0)

Rectangular pulses of `width` minutes every `period` minutes.

The family closest to what an insulin pump natively does — a bolus IS a
pulse — so a designed probe in this family needs no reshaping to be
deliverable. Duty cycle `width/period` trades peak amplitude against mean
dose, which under a safety bound is usually the binding trade.
"""
struct PulseTrainSignal <: AbstractProbeSignal
    period::Float64
    width::Float64
    amplitude::Float64
    offset::Float64
end

PulseTrainSignal(period::Real, width::Real, amplitude::Real; offset::Real = 0.0) =
    PulseTrainSignal(Float64(period), Float64(width), Float64(amplitude), Float64(offset))

render(s::PulseTrainSignal, t::Real) =
    s.period > 0 ? s.offset + (mod(float(t), s.period) < s.width ? s.amplitude : 0.0) :
                   s.offset

probe_params(s::PulseTrainSignal) = [s.period, s.width, s.amplitude]
function with_params(s::PulseTrainSignal, θ::AbstractVector{<:Real})
    θ[1] > 0 || throw(ArgumentError("pulse period must be > 0, got $(θ[1])"))
    θ[2] >= 0 || throw(ArgumentError("pulse width must be >= 0, got $(θ[2])"))
    return PulseTrainSignal(θ[1], θ[2], θ[3], s.offset)
end

# ─────────────────────────────────────────────────────────────────────────
# CONSTRAINTS

"""
    SignalConstraints(; u_min, u_max, du_max, energy_budget, mean_max)

What the actuator and safety allow. Applied by `sample_signal`, so no
designed probe can be scored on a trajectory it could not have produced.

`u_min` is NOT −∞ by default and that matters: insulin delivery is
non-negative, so a probe designed without that bound is optimised over
inputs the pump cannot deliver and its predicted information is
unachievable. `du_max` bounds the per-sample change for a rate-limited
pump; `energy_budget` bounds `Σ u² dt`; `mean_max` bounds the average dose,
which is the safety-relevant quantity a peak bound does not capture.
"""
struct SignalConstraints
    u_min::Float64
    u_max::Float64
    du_max::Float64
    energy_budget::Float64
    mean_max::Float64
end

SignalConstraints(; u_min::Real = 0.0, u_max::Real = Inf, du_max::Real = Inf,
                   energy_budget::Real = Inf, mean_max::Real = Inf) =
    SignalConstraints(Float64(u_min), Float64(u_max), Float64(du_max),
                      Float64(energy_budget), Float64(mean_max))

"""
    sample_signal(sig, t0, dt, n, cons) -> Vector{Float64}

Render `sig` onto the control grid and PROJECT it onto the constraint set.

Projection is applied here rather than trusted to the optimiser because a
criterion evaluated on an unrealisable input is worse than a wrong number
— it is a number describing a different experiment. Clipping then
rate-limiting is a projection, not the exact one onto the intersection, and
that is stated rather than implied: the exact projection is a QP and the
ordering here can leave the rate bound marginally violated after clipping.
"""
function sample_signal(sig::AbstractProbeSignal, t0::Real, dt::Real, n::Int,
                        cons::SignalConstraints)
    u = [render(sig, t0 + (k - 1) * dt) for k in 1:n]
    @inbounds for k in eachindex(u)
        u[k] = clamp(u[k], cons.u_min, cons.u_max)
        if k > 1 && isfinite(cons.du_max)
            u[k] = clamp(u[k], u[k-1] - cons.du_max, u[k-1] + cons.du_max)
        end
    end
    # Energy and mean are SCALED rather than clipped: clipping them would
    # distort the waveform's shape, which is the thing being designed.
    if isfinite(cons.energy_budget)
        e = sum(abs2, u) * dt
        e > cons.energy_budget && (u .*= sqrt(cons.energy_budget / e))
    end
    if isfinite(cons.mean_max)
        m = sum(u) / length(u)
        m > cons.mean_max && (u .*= cons.mean_max / m)
    end
    # Re-clip: scaling can push a sample back below u_min (e.g. negative
    # insulin) even though it fixed the aggregate.
    @inbounds for k in eachindex(u)
        u[k] = clamp(u[k], cons.u_min, cons.u_max)
    end
    return u
end

# ─────────────────────────────────────────────────────────────────────────
# STATE INFORMATION

"""
    state_transition_rollout(model, x0, u, d, t0, dt) -> (Φ_end, Φs, xs)

Propagate `Φ = ∂x(t)/∂x₀` along the trajectory `u` drives, returning the
final transition matrix, the sequence, and the states visited.

`Φ₀ = I`. THIS IS THE WHOLE DIFFERENCE from `sensitivity_rollout` in
`oed_fim.jl`, which starts at zero because it propagates parameter
sensitivity and treats the initial state as known. Getting this wrong
silently converts a state-estimation design problem into a
parameter-identification one.

`Φ_{k+1} = (I + dt·A_k)·Φ_k`, the same explicit-Euler variational update
`sensitivity_rollout` uses, while the state advances by the model's own
integrator. First order in `dt` and adequate for RANKING candidate probes;
if an absolute Cramér–Rao bound is wanted rather than a comparison, match
the integrator.
"""
function state_transition_rollout(model::AbstractModel, x0::AbstractVector{<:Real},
                                   u::AbstractVector{<:Real},
                                   d::AbstractVector{<:Real},
                                   t0::Real, dt::Real)
    n = length(x0)
    Φ = Matrix{Float64}(I, n, n)
    Φs = Matrix{Float64}[]
    xs = Vector{Float64}[]
    x = collect(float.(x0)); tk = float(t0)
    ubuf = zeros(length(control_input_names(model)))
    dd = collect(float.(d))
    for k in eachindex(u)
        push!(xs, copy(x)); push!(Φs, copy(Φ))
        ubuf[1] = u[k]
        A = Matrix{Float64}(linearize_model(model, x, ubuf, dd, tk))
        Φ = (I + dt .* A) * Φ
        x = advance(model, x, ubuf, dd, tk, dt)
        tk += dt
    end
    return Φ, Φs, xs
end

"""
    state_information(model, x0, u, d, t0, dt; sensor, Rinv, scale) -> Matrix

`M = Σ_k Φ_kᵀ H_kᵀ R⁻¹ H_k Φ_k` — the Fisher information the measurement
record carries about the INITIAL STATE, equivalently the precision-weighted
empirical observability Gramian \\cite{lallSubspace2002}.

`H_k` is re-evaluated at every visited state rather than held constant.
`oed_fim.jl` holds it fixed and says why that is exact for a linear
observable; it is not exact in general, and for input design the whole
point is that the trajectory moves.

# SCALED BY DEFAULT

`scale = true` returns `D·M·D` with `D = diag(state_scales)`, making the
result dimensionless. Unscaled, a model whose states span `1e2` to `1e-3`
produces a Gramian whose determinant is a statement about units. Pass
`scale = false` only if you are supplying your own weighting.
"""
function state_information(model::AbstractModel, x0::AbstractVector{<:Real},
                            u::AbstractVector{<:Real}, d::AbstractVector{<:Real},
                            t0::Real, dt::Real;
                            sensor::SensorModel,
                            Rinv::Union{Nothing,AbstractMatrix} = nothing,
                            scale::Bool = true)
    _, Φs, xs = state_transition_rollout(model, x0, u, d, t0, dt)
    hmap = measurement_map(model, sensor)
    ny = length(sensed_names(sensor))
    Ri = Rinv === nothing ? Matrix{Float64}(I, ny, ny) : Matrix{Float64}(Rinv)
    n = length(x0)
    M = zeros(n, n)
    for (Φ, x) in zip(Φs, xs)
        H = Matrix{Float64}(numerical_jacobian(hmap, x))
        HΦ = H * Φ
        M .+= HΦ' * Ri * HΦ
    end
    if scale
        sc = state_scales(model)
        nm = state_names(model)
        D = Diagonal([get(sc, s, 1.0) for s in nm])
        M = D * M * D
    end
    return Matrix(Symmetric(M))
end

"""
    target_information(M, idx; ridge = 1e-12) -> Matrix

Information about the states at `idx` after MARGINALISING the rest — the
Schur complement `M_ss − M_sn·M_nn⁻¹·M_ns`.

# WHY NOT `M[idx, idx]`

That submatrix answers "how well could I know these states if I already
knew all the others", which is not a question anyone is in a position to
ask: the nuisance states must be inferred from the same record, and their
uncertainty propagates into the targets through the off-diagonal blocks.
The submatrix is therefore an UPPER BOUND on available information, and on
a strongly coupled model it can exceed the truth by orders of magnitude.

`pinv` on the nuisance block, not `inv`: an unobservable nuisance direction
makes `M_nn` singular, and that is a normal situation rather than an error
— it means the record says nothing about that direction, so it should
contribute nothing to the correction rather than raise.

This is Ds-optimality (Pukelsheim 1993 §2.14; Fedorov 1972 — neither in
refs.bib).
"""
function target_information(M::AbstractMatrix, idx::AbstractVector{Int};
                             ridge::Real = 1e-12)
    n = size(M, 1)
    all(1 .<= idx .<= n) || throw(ArgumentError(
        "target indices $idx out of range for a $(n)x$(n) information matrix"))
    nuis = setdiff(1:n, idx)
    Mss = M[idx, idx]
    isempty(nuis) && return Matrix(Symmetric(Mss))
    Mnn = M[nuis, nuis] + ridge * I
    Msn = M[idx, nuis]
    return Matrix(Symmetric(Mss - Msn * pinv(Mnn) * Msn'))
end

"""
    e_optimality(F; ridge = 1e-12) -> Float64

`λ_min(F)` — the worst-case criterion, and the one that matches "can I
learn this state AT ALL".

D-optimality maximises a volume and will happily trade a direction away to
nothing if others improve enough; E-optimality cannot, because it is
limited by the least informative direction. For observability questions
that is the honest criterion: a Gramian with one near-zero eigenvalue
describes an experiment that leaves one combination of states unknown, and
`log det` can hide that behind the others.
"""
e_optimality(F::AbstractMatrix; ridge::Real = 1e-12) =
    minimum(eigvals(Matrix(Symmetric(F)) + ridge * I))

"""
    t_optimality(F) -> Float64

`tr(F)`, total information summed over directions. Cheap, never singular,
and INSENSITIVE TO CONDITIONING — it can be large while one direction is
unobservable, which is exactly what `e_optimality` exists to catch. Use as
a screen, not as a verdict.
"""
t_optimality(F::AbstractMatrix) = tr(Matrix(Symmetric(F)))

"""
    unobservability_index(M; ridge = 1e-12) -> Float64

`λ_max / λ_min` of the information matrix: how much worse the least
observable direction is than the best.

Large values mean the estimate is effectively rank-deficient no matter how
long you observe — the "measures of unobservability" reading (Krener &
Ide, CDC 2009; not in refs.bib). Reported alongside a criterion because a
probe can improve `det` while making conditioning worse, and a filter run
on the result will be the thing that discovers it.
"""
function unobservability_index(M::AbstractMatrix; ridge::Real = 1e-12)
    λ = eigvals(Matrix(Symmetric(M)) + ridge * I)
    lo = minimum(λ)
    lo <= 0 && return Inf
    return maximum(λ) / lo
end

# ─────────────────────────────────────────────────────────────────────────
# DESIGN

"""
    ProbeDesign

The outcome of a design: the signal, its realised samples, the criterion
value, and diagnostics that say whether the number is trustworthy.

`baseline_score` is the criterion under the nominal input, so `score` is
always readable as an improvement rather than as a bare magnitude.
`conditioning` is `unobservability_index` on the target block — a design
whose score rose while conditioning collapsed is a design that traded a
state away.
"""
struct ProbeDesign{S<:AbstractProbeSignal}
    signal::S
    samples::Vector{Float64}
    score::Float64
    baseline_score::Float64
    conditioning::Float64
    targets::Vector{Symbol}
    criterion::Symbol
    converged::Bool
end

"""
    probe_objective(model, sig, x0, d, t0, dt, n; targets, sensor, cons, criterion, Rinv)
        -> Float64

Score one candidate signal. Larger is better for every criterion offered,
so an optimiser can maximise uniformly.
"""
function probe_objective(model::AbstractModel, sig::AbstractProbeSignal,
                          x0::AbstractVector{<:Real}, d::AbstractVector{<:Real},
                          t0::Real, dt::Real, n::Int;
                          targets::Vector{Int}, sensor::SensorModel,
                          cons::SignalConstraints, criterion::Symbol = :e,
                          Rinv::Union{Nothing,AbstractMatrix} = nothing)
    u = sample_signal(sig, t0, dt, n, cons)
    M = state_information(model, x0, u, d, t0, dt; sensor = sensor, Rinv = Rinv)
    F = target_information(M, targets)
    criterion === :e && return e_optimality(F)
    criterion === :d && return d_optimality(F)
    criterion === :a && return a_optimality(F)
    criterion === :t && return t_optimality(F)
    throw(ArgumentError(
        "unknown criterion :$criterion; expected :e, :d, :a or :t. " *
        "See e_optimality for why :e is the default for observability."))
end

"""
    design_probe(model, x0, targets; sensor, family, constraints, horizon, dt, ...)
        -> ProbeDesign

Search a signal family for the input that maximises information about
`targets`, inferred from `sensor`.

`targets` are STATE NAMES. They are resolved through `state_names`, so a
name that is an observable rather than a state is refused rather than
silently missed — `:G_t` is not a Hovorka state, `:Q1` is, and the two are
related by a volume.

# WHAT THIS IS AND IS NOT

It is a LOCAL design. `M` is built from the linearisation along one
trajectory from one `x0`, so the result is optimal for the neighbourhood it
was computed in, exactly as the linearised Gramian is. Robust designs
average the criterion over a distribution of `x0` and parameters — the
back-off idea in `galvaninBackoff2010` and the online redesign in
`galvaninOnline2009` — and are the natural extension of this function
rather than a different one: pass several `x0` and average.

Nelder–Mead over the family's parameters. Derivative-free is the right
default here because `sample_signal` clips, and clipping makes the
objective non-smooth wherever a constraint activates; a gradient method
would need the projection differentiated or smoothed.
"""
function design_probe(model::AbstractModel, x0::AbstractVector{<:Real},
                       targets::Vector{Symbol};
                       sensor::SensorModel,
                       family::AbstractProbeSignal,
                       constraints::SignalConstraints = SignalConstraints(),
                       horizon::Int = 48,
                       dt::Real = 5.0,
                       t0::Real = 0.0,
                       d::Union{Nothing,AbstractVector{<:Real}} = nothing,
                       criterion::Symbol = :e,
                       u_nominal::Union{Nothing,Real} = nothing,
                       Rinv::Union{Nothing,AbstractMatrix} = nothing,
                       lower::Union{Nothing,Vector{Float64}} = nothing,
                       upper::Union{Nothing,Vector{Float64}} = nothing,
                       iterations::Int = 200)
    nm = state_names(model)
    idx = map(targets) do s
        i = findfirst(==(s), nm)
        i === nothing && throw(ArgumentError(
            "target :$s is not a state of $(nameof(typeof(model))); it has " *
            "$nm. Observables are not states — see glucose_state."))
        i
    end
    dd = d === nothing ? zeros(length(disturbance_input_names(model))) : collect(float.(d))
    x0f = collect(float.(x0))

    # BASELINE IS THE NOMINAL INPUT, not zero.
    #
    # This line previously read `fill(clamp(constraints.u_min, ...))`, i.e.
    # `fill(0.0)` — precisely what the comment above it forbade. The effect
    # was to score every probe against NO INSULIN rather than against
    # basal, so a designed probe was credited with the information carried
    # by the large negative step from basal to zero. Measured gains of
    # "54x" on Hovorka were mostly that step.
    #
    # `u_nominal` defaults to the input that HOLDS the model at its
    # operating point, which is the only input a probe should have to beat:
    # anything else confuses "this waveform is informative" with "leaving
    # basal is informative".
    u_base = u_nominal === nothing ? equilibrium_basal(model) : Float64(u_nominal)
    u_nom = fill(clamp(u_base, constraints.u_min, constraints.u_max), horizon)
    M0 = state_information(model, x0f, u_nom, dd, t0, dt; sensor = sensor, Rinv = Rinv)
    F0 = target_information(M0, idx)
    base = criterion === :e ? e_optimality(F0) :
           criterion === :d ? d_optimality(F0) :
           criterion === :a ? a_optimality(F0) : t_optimality(F0)

    θ0 = probe_params(family)
    obj = θ -> begin
        s = try
            with_params(family, θ)
        catch
            return Inf                     # infeasible parameterisation
        end
        v = probe_objective(model, s, x0f, dd, t0, dt, horizon;
                            targets = idx, sensor = sensor, cons = constraints,
                            criterion = criterion, Rinv = Rinv)
        return isfinite(v) ? -v : Inf      # Optim minimises
    end

    res = if lower !== nothing && upper !== nothing
        Optim.optimize(obj, lower, upper, θ0, Optim.Fminbox(Optim.NelderMead()),
                       Optim.Options(iterations = iterations))
    else
        Optim.optimize(obj, θ0, Optim.NelderMead(),
                       Optim.Options(iterations = iterations))
    end

    θ̂ = Optim.minimizer(res)
    best = with_params(family, θ̂)
    u = sample_signal(best, t0, dt, horizon, constraints)
    M = state_information(model, x0f, u, dd, t0, dt; sensor = sensor, Rinv = Rinv)
    F = target_information(M, idx)
    score = -Optim.minimum(res)

    return ProbeDesign(best, u, score, base, unobservability_index(F),
                       copy(targets), criterion, Optim.converged(res))
end

"""
    information_report(model, x0, u; sensor, d, t0, dt) -> Dict{Symbol,Any}

Per-state diagnostics for one input: marginal information about each state
individually, the conditioning of the whole Gramian, and the least
observable direction.

`:least_observable_direction` is the eigenvector of the smallest
eigenvalue, in SCALED coordinates — the combination of states this
experiment leaves most uncertain. It is the actionable output: it names
what to probe for next, which a scalar criterion cannot.
"""
function information_report(model::AbstractModel, x0::AbstractVector{<:Real},
                             u::AbstractVector{<:Real};
                             sensor::SensorModel,
                             d::Union{Nothing,AbstractVector{<:Real}} = nothing,
                             t0::Real = 0.0, dt::Real = 5.0,
                             Rinv::Union{Nothing,AbstractMatrix} = nothing)
    nm = state_names(model)
    dd = d === nothing ? zeros(length(disturbance_input_names(model))) : collect(float.(d))
    M = state_information(model, collect(float.(x0)), u, dd, t0, dt;
                          sensor = sensor, Rinv = Rinv)
    marg = Dict{Symbol,Float64}()
    for (i, s) in pairs(nm)
        marg[s] = only(target_information(M, [i]))
    end
    E = eigen(Matrix(Symmetric(M)))
    return Dict{Symbol,Any}(
        :marginal_information => marg,
        :conditioning         => unobservability_index(M),
        :total_information    => t_optimality(M),
        :worst_eigenvalue     => minimum(E.values),
        :least_observable_direction =>
            Dict(nm[j] => E.vectors[j, argmin(E.values)] for j in eachindex(nm)),
    )
end

"""
    designed_waveform_library(model, x0, target_groups; sensor, families, ...)
        -> WaveformLibrary

Build a `WaveformLibrary` whose members are DESIGNED rather than random —
one optimised probe per (target group × family), plus the mandatory
passthrough.

# WHY THIS REPLACES `random_waveform_library`

A random library is a valid probe set and was the right placeholder, but
its members carry no claim: nothing relates a waveform to the states it
informs, so `ProbeWaveform.informs` was assigned rather than derived. Here
`informs` is the target group the waveform was optimised FOR, and the
achieved criterion is measured, so a dual controller selecting from this
library is choosing among probes with known information content.

The passthrough is preserved because a dual controller must be able to
decline to probe; a library that forces injection is not one
\\cite{heirungDual2017}.
"""
function designed_waveform_library(model::AbstractModel, x0::AbstractVector{<:Real},
                                    target_groups::Vector{Vector{Symbol}};
                                    sensor::SensorModel,
                                    families::Vector{<:AbstractProbeSignal},
                                    constraints::SignalConstraints = SignalConstraints(),
                                    horizon::Int = 12,
                                    dt::Real = 5.0,
                                    criterion::Symbol = :e,
                                    base_amplitude::Real = 1.0,
                                    scales = (1, 2, 4),
                                    iterations::Int = 60)
    waves = ProbeWaveform[passthrough_waveform(horizon)]
    designs = ProbeDesign[]
    for grp in target_groups, fam in families
        des = design_probe(model, x0, grp; sensor = sensor, family = fam,
                            constraints = constraints, horizon = horizon,
                            dt = dt, criterion = criterion, iterations = iterations)
        push!(designs, des)
        peak = maximum(abs, des.samples)
        shape = peak > 0 ? des.samples ./ peak : des.samples
        label = Symbol(lowercase(String(nameof(typeof(fam)))), "_",
                       join(String.(grp), "_"))
        push!(waves, ProbeWaveform(label, shape, copy(grp)))
    end
    return WaveformLibrary(waves, collect(scales), Float64(base_amplitude)), designs
end

# ─────────────────────────────────────────────────────────────────────────
# PER-MODEL DESIGN SPECIFICATION
#
# What to design, for which model, under what limits. Separated from the
# generator so the choices are inspectable and testable without running a
# code-emission step — the same split `ModelSpec` has from `gen/generate.jl`.

"""
    ProbeSpec

The declarative recipe for one model's signal library: which state groups
to probe for, which families to search, and what the actuator allows.

Everything here is DERIVED FROM THE MODEL by `default_probe_spec` rather
than written as literals. That is not stylistic. A probe amplitude of
"1.0" means mU/min on Hovorka and pmol/kg/min on UVA/Padova, quantities
that differ by roughly a factor of 57, and a package-wide literal would
reproduce exactly the defect that made a weight-rule basal deliver a
57-fold overdose to UVA/Padova.
"""
struct ProbeSpec
    model_key::Symbol
    x0::Vector{Float64}
    target_groups::Vector{Vector{Symbol}}
    families::Vector{AbstractProbeSignal}
    constraints::SignalConstraints
    horizon::Int
    dt::Float64
    criterion::Symbol
end

"""
    default_probe_spec(model; horizon, dt, n_tones, amplitude_factor) -> ProbeSpec

A model's own probe recipe, with every quantity taken from the model.

# HOW EACH CHOICE IS DERIVED

  * `x0` — the fasting equilibrium (`FASTING_STATE_MMOL`), so the design is
    local to the operating point the controller actually starts from.
  * amplitude and offset — multiples of `equilibrium_basal(model)`, which
    is in the model's OWN input units by construction. A probe of
    ±`amplitude_factor`× basal about basal is therefore the same
    physiological perturbation on every model, which no literal can be.
  * `u_min = 0` — insulin delivery is non-negative. Designing without that
    bound optimises over inputs no pump can deliver.
  * frequency grid — `log_frequency_grid` across the band set by the
    model's own eigenvalues (`model_time_constants`), so tones land where
    the dynamics can respond rather than where a default put them.
  * PRBS clock — the fast time constant, the corner beyond which the plant
    filters the excitation out.
  * target groups — each state ALONE. Per-state groups are the useful
    default because the Schur complement makes "information about this
    state, with everything else a nuisance" a different and harder question
    than the joint one, and it is the per-state answer a dual controller
    needs when deciding what it currently lacks.
"""
function default_probe_spec(model::AbstractModel;
                             horizon::Int = 24,
                             dt::Real = 5.0,
                             n_tones::Int = 4,
                             amplitude_factor::Real = 1.0,
                             criterion::Symbol = :e,
                             targets::Union{Nothing,Vector{Vector{Symbol}}} = nothing)
    nm = state_names(model)
    f  = FASTING_STATE_MMOL
    x0 = [Float64(f[s]) for s in nm]
    d0 = zeros(length(disturbance_input_names(model)))

    basal = equilibrium_basal(model)
    # A model that needs no exogenous insulin at equilibrium (Bergman folds
    # basal into `Ib`) still needs a probe SCALE. Falling back to the
    # state scale of the glucose state keeps the amplitude in the model's
    # own units rather than reintroducing a literal.
    scale = basal > 0 ? basal :
            get(state_scales(model), glucose_state(model), 1.0) * 1e-2
    amp = Float64(amplitude_factor) * scale

    t_fast, t_slow = model_time_constants(model, x0, [basal], d0)
    freqs = log_frequency_grid(n_tones, t_fast, t_slow)

    families = AbstractProbeSignal[
        MultisineSignal(freqs, fill(amp / n_tones, n_tones),
                        schroeder_phases(n_tones); offset = basal),
        PRBSSignal(6, max(t_fast, dt), amp; offset = basal, seed = 20260815),
        PulseTrainSignal(max(4dt, t_fast), max(dt, t_fast / 2), amp; offset = basal),
    ]

    cons = SignalConstraints(; u_min = 0.0,
                              u_max = basal + 4amp,
                              mean_max = basal + amp)

    grps = targets === nothing ? [[s] for s in nm] : targets
    return ProbeSpec(model_key(model), x0, grps, families, cons,
                     horizon, Float64(dt), criterion)
end
