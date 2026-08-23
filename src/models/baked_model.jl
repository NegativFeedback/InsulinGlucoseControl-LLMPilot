# src/models/baked_model.jl
#
# Ahead-of-time generation and the integrator choice:  tex/main.tex [TEX:baked]
#
# `BakedModel` — an `AbstractModel` backed by generated code rather than a
# live symbolic system. Same contract as `HovorkaModel`; the estimators and
# controllers cannot tell the difference, because they only ever call
# `advance` / `observable_value`.
#
# ── WHY BOTH PATHS EXIST ─────────────────────────────────────────────
#
# `HovorkaModel` keeps a live `ODESystem` and can be manipulated
# symbolically at runtime — composing new equations, re-running
# `structural_simplify` on something assembled on the fly. `BakedModel`
# cannot. What `BakedModel` buys is that the symbolic stack stops being a
# runtime dependency: it is needed once, in gen/, to produce the artifacts.
#
# The distinction that matters, and it is easy to conflate: ONLINE
# LINEARIZATION and ONLINE SYMBOLICS are different things. You need
# symbolic representation to DERIVE a Jacobian, not to EVALUATE one. The
# baked `J!` is a function of (x, p, t), so it yields a fresh linearization
# at any operating point, on any tick, with no symbolic machinery present.
# Full online linearization survives baking. What does not survive is
# STRUCTURAL change — new equations, new variables, re-simplification.
#
# Concretely: the EKF is unaffected either way. It forms `F` through
# `numerical_jacobian` over `advance`, so it never touches a symbolic
# object regardless of which model backs it.
#
# ── LITERATURE ───────────────────────────────────────────────────────
#   See src/models/hovorka.jl — the equations are identical by
#   construction; this file changes only how they are evaluated.

"""
    BakedIntegrator

How a `BakedModel` advances state. Two implementations, and the choice is
about dependencies rather than accuracy alone:

- `SolverIntegrator` — an OrdinaryDiffEq algorithm. Same numerics as
  `HovorkaModel`, adaptive, stiff-capable. Use for anything whose results
  are going in a paper.
- `RK4Integrator` — fixed-step, dependency-free, ~20 lines. Exists because
  it is the only path that survives to the C/MATLAB surface: a baked RHS
  plus fixed-step RK4 needs no Julia runtime at all. Accuracy is entirely
  yours to justify via `substeps`.
"""
abstract type BakedIntegrator end

"""
    SolverIntegrator(alg)

Advance a `BakedModel` with an OrdinaryDiffEq algorithm — adaptive, with
the error control and stiffness handling that implies. Requires the Julia
runtime, so it is NOT available across the C/MATLAB surface; use
`RK4Integrator` there. See `BakedIntegrator` for the tradeoff.
"""
struct SolverIntegrator{A} <: BakedIntegrator
    alg::A
end

"""
    RK4Integrator(substeps = 10)

Fixed-step classical RK4 with `substeps` steps per `dt`. Dependency-free,
which is what lets a baked model cross to C and MATLAB without a Julia
runtime, and DETERMINISTIC — the same inputs give the same trajectory on
any machine.

Accuracy is entirely the caller's to justify: there is no error control, so
`substeps` is the only knob and a number that happens to look stable is not
a convergence argument. See `BakedIntegrator`.
"""
struct RK4Integrator <: BakedIntegrator
    substeps::Int
    function RK4Integrator(substeps::Int = 10)
        substeps >= 1 || throw(ArgumentError("substeps must be >= 1, got $substeps"))
        new(substeps)
    end
end

"""
    BakedModel{P,I} <: AbstractModel

A model whose RHS, Jacobians and observed variables are generated code.

Fields:
- `f!`, `J!`, `Jp!` — in-place RHS, ∂f/∂x, ∂f/∂θ from gen/generate.jl
- `observed_fns` — eliminated variables as callables, keyed by symbol.
  This is what replaces `HovorkaModel`'s hand-written `:G_t => Q1/VG`
  special case with something general: any variable `structural_simplify`
  eliminated is recoverable here, not just the one that was worth
  special-casing by hand.
- `states`, `params` — FROZEN orderings. `HovorkaModel.advance` carries a
  "assumes sol.u[end] returns values in the same order as
  post_simplify_states" caveat; here the ordering is written down at
  generation time rather than assumed.
- `patient_params` — per-patient overrides, same role as in `HovorkaModel`
- `defaults` — full default parameter vector, overridden by the above
- `integrator`
- `source_hash` — provenance, checked against the symbolic source

Parameterized on the CALLABLES (`F`, `J`, `JP`, `O`) as well as on `P` and
`I`. `Function` is an ABSTRACT type, so `f!::Function` makes every RHS
evaluation a dynamic dispatch — the same mistake `HovorkaModel`'s docstring
warns about, and worse here for two reasons: `f!` is called inside the
integrator's inner loop, and dynamic dispatch is exactly what `juliac
--trim` prohibits. An abstractly-typed field would have silently cancelled
the main reason for baking in the first place.

`observed_fns` is likewise parameterized rather than `Dict{Symbol,Function}`;
pass a `NamedTuple` of concretely-typed functions to keep it inferable.
"""
struct BakedModel{P<:NamedTuple, I<:BakedIntegrator, F, J, JP, O} <: AbstractModel
    f!::F
    J!::J
    Jp!::JP
    observed_fns::O
    states::Vector{Symbol}
    params::Vector{Symbol}
    control_inputs::Vector{Symbol}
    disturbance_inputs::Vector{Symbol}
    state_scales::Dict{Symbol,Float64}
    nonnegative::Vector{Symbol}
    simulator_capable::Bool
    design_capable::Bool
    glucose_units::Symbol
    # CARRIED AS A FIELD, not looked up. `model_key` scans MODEL_REGISTRY
    # constructing a model per spec to match state names; doing that on the
    # insulin path would put a registry walk inside every dose conversion.
    insulin_units::Symbol
    # Carried for the same reason `insulin_units` is: a registry lookup
    # keyed on state names has no place on a per-tick conversion path.
    meal_units::Symbol
    patient_params::P
    defaults::Dict{Symbol,Float64}
    integrator::I
    source_hash::String
end

# CARRIED, NOT HARDCODED. These were both `true` on this generic type, which
# meant baking a design-only model silently promoted it to a plant — Bergman
# is `is_simulator_capable = false` symbolically for documented reasons, and
# `baked_bergman` reported `true`. Same class of bug as the `[:U_i]` channel
# names that used to be written here.
is_simulator_capable(m::BakedModel) = m.simulator_capable
is_design_capable(m::BakedModel) = m.design_capable
glucose_units(m::BakedModel) = m.glucose_units
insulin_units(m::BakedModel) = m.insulin_units
meal_units(m::BakedModel) = m.meal_units

state_names(m::BakedModel) = m.states
observable_names(m::BakedModel) = vcat(m.states, collect(keys(m.observed_fns)))

# CARRIED, NOT HARDCODED. These were previously `[:U_i]` / `[:D_g]` written
# directly on this generic type, so every baked model — whatever it actually
# was — claimed Hovorka's channel names. The values now come from the
# artifact, where generation derived the input SET and ORDER from the
# compiled system and validated the control/disturbance PARTITION declared in
# MODEL_REGISTRY against it. See gen/generate.jl's validate_input_partition.
control_input_names(m::BakedModel) = m.control_inputs
disturbance_input_names(m::BakedModel) = m.disturbance_inputs

"""
    param_vector(m::BakedModel, u_actual, d_g_rate) -> Vector{Float64}

Assembles the parameter vector in the FROZEN `m.params` order: defaults,
overridden by `patient_params`, with the two structural inputs written in
last. Ordering comes from the generated artifact, so it cannot silently
disagree with the generated `f!`.
"""
function param_vector(m::BakedModel, u_actual::AbstractVector{<:Real},
                       d_g_rate::AbstractVector{<:Real})
    length(u_actual) == length(m.control_inputs) || throw(DimensionMismatch(
        "got $(length(u_actual)) control input(s) but this model has " *
        "$(length(m.control_inputs)): $(m.control_inputs)"))
    length(d_g_rate) == length(m.disturbance_inputs) || throw(DimensionMismatch(
        "got $(length(d_g_rate)) disturbance input(s) but this model has " *
        "$(length(m.disturbance_inputs)): $(m.disturbance_inputs)"))
    p = Vector{Float64}(undef, length(m.params))
    for (i, sym) in pairs(m.params)
        ci = findfirst(==(sym), m.control_inputs)
        di = ci === nothing ? findfirst(==(sym), m.disturbance_inputs) : nothing
        # Inputs are matched BY NAME against the artifact's own input lists —
        # previously `sym === :U_i` / `:D_g` literals, which is why every baked
        # model had to be Hovorka-shaped.
        if ci !== nothing
            p[i] = Float64(u_actual[ci])
        elseif di !== nothing
            p[i] = Float64(d_g_rate[di])
        elseif haskey(m.patient_params, sym)
            p[i] = Float64(m.patient_params[sym])
        elseif haskey(m.defaults, sym)
            p[i] = m.defaults[sym]
        else
            # Explicit branches, NOT nested `get(d, k, throw(...))`. Julia
            # evaluates a `get` default EAGERLY, so the throw fired on the
            # first parameter examined whether or not the key was present —
            # reporting "no value for parameter F01" while HOVORKA_DEFAULTS
            # contained F01 perfectly well. The generator was fine; this was.
            throw(ArgumentError(
                "no value for parameter $sym: absent from both patient_params " *
                "$(keys(m.patient_params)) and the generated defaults " *
                "($(length(m.defaults)) entries)"))
        end
    end
    return p
end

# ── advance ──────────────────────────────────────────────────────────

function advance(m::BakedModel{P,RK4Integrator}, x::AbstractVector{<:Real},
                  u_actual::AbstractVector{<:Real}, d_g_rate::AbstractVector{<:Real},
                  t::Real, dt::Real) where {P}
    p = param_vector(m, u_actual, d_g_rate)
    n = length(x)
    h = dt / m.integrator.substeps
    u = collect(float.(x))
    k1 = similar(u); k2 = similar(u); k3 = similar(u); k4 = similar(u); tmp = similar(u)
    tk = float(t)
    for _ in 1:m.integrator.substeps
        m.f!(k1, u, p, tk)
        @. tmp = u + 0.5h * k1
        m.f!(k2, tmp, p, tk + 0.5h)
        @. tmp = u + 0.5h * k2
        m.f!(k3, tmp, p, tk + 0.5h)
        @. tmp = u + h * k3
        m.f!(k4, tmp, p, tk + h)
        @. u = u + (h / 6) * (k1 + 2k2 + 2k3 + k4)
        tk += h
    end
    return u   # domain check belongs on the true trajectory, not here — see check_state_domain
end

# SolverIntegrator's `advance` MOVED to ext/IGCSolverExt.jl (2026-08-21).
# It is the only thing in the core that needed OrdinaryDiffEq, and a solver
# package cannot be in a --trim'ed shared library: it does runtime code
# generation. The STRUCT stays here so a caller can name the integrator
# without the extension; only the method that calls `solve` left.
#
# Constructing a BakedModel with SolverIntegrator and calling advance
# without `using OrdinaryDiffEq` is therefore a MethodError naming the
# argument types -- which is the correct diagnosis, if a terse one.

"""
    nonnegative_states(m::BakedModel)
    state_scales(m::BakedModel)

Per-state physical metadata, CARRIED from the artifact.

This was previously a documented gap: `nonnegative_states(::BakedModel)`
returned `Symbol[]`, so the baked path — the MAIN runtime path — got weaker
domain checking than the symbolic one, and state scales existed only as a
Hovorka-specific constant with no generic accessor at all. Two pieces of the
same kind of metadata, handled two different ways, neither available where
it was most needed.

Both now come from `MODEL_REGISTRY` via the generated artifact, validated at
generation time against the derived state set (see
`validate_state_metadata`). Nothing symbolic knows that `Q1` is around
100 mmol or that it cannot go negative, so it is declared once per model
rather than inferred.
"""
nonnegative_states(m::BakedModel) = m.nonnegative
state_scales(m::BakedModel) = m.state_scales

"""
    observable_value(m::BakedModel, sym, x) -> Float64
    observable_value(m::BakedModel, sym, x, u_actual, d_rate) -> Float64

True state by index, otherwise an eliminated variable evaluated through its
generated function. Generic — no per-variable special-casing.

The 3-arg form `observable_value(m, sym, x)` builds `param_vector` with
zero inputs. It is correct only while the observed equation is algebraic
in the states alone. The 5-arg form forwards live `u_actual`/`d_rate` so
an input-dependent observed variable is evaluated with the inputs that
actually acted. Prefer the 5-arg form whenever live inputs are available
(e.g. inside `measure`); the 3-arg form is retained for call sites that
have no live inputs (logging, metrics) where the inputs are definitionally
0 for the current model set.
"""
function observable_value(m::BakedModel, sym::Symbol, x::AbstractVector{<:Real})
    idx = findfirst(==(sym), m.states)
    idx !== nothing && return Float64(x[idx])
    fn = get(m.observed_fns, sym, nothing)
    fn === nothing && throw(ArgumentError(
        "cannot resolve observable $sym for BakedModel — not a state and not among " *
        "the generated observed variables $(collect(keys(m.observed_fns)))"))
    # Safe fallback: current generated models have no input-dependent observed
    # equations (G_t = Q1/(VG*BW) is state-only), so zero-input evaluation is
    # exact. If a future `gen/generate.jl` ever emits an input-dependent
    # observed, add an `observed_uses_inputs` set to the artifact and throw
    # here when it is non-empty — the 5-arg form below is already the correct
    # call site for that case.
    zc = zeros(length(m.control_inputs)); zd = zeros(length(m.disturbance_inputs))
    return Float64(fn(x, param_vector(m, zc, zd), 0.0))
end

function observable_value(m::BakedModel, sym::Symbol, x::AbstractVector{<:Real},
                          u_actual::AbstractVector{<:Real}, d_rate::AbstractVector{<:Real})
    idx = findfirst(==(sym), m.states)
    idx !== nothing && return Float64(x[idx])
    fn = get(m.observed_fns, sym, nothing)
    fn === nothing && throw(ArgumentError(
        "cannot resolve observable $sym for BakedModel — not a state and not among " *
        "the generated observed variables $(collect(keys(m.observed_fns)))"))
    return Float64(fn(x, param_vector(m, u_actual, d_rate), 0.0))
end
function observable_value(m::BakedModel, sym::Symbol, x::AbstractVector{<:Real},
                          u::Real, d::Real)
    _assert_single_channel(m, :observable_value)
    return observable_value(m, sym, x, Float64[u], Float64[d])
end

# ── online linearization ─────────────────────────────────────────────

"""
    linearize_model(m::BakedModel, x, u_actual, d_g_rate, t) -> Matrix{Float64}

The CONTINUOUS-time Jacobian A = ∂f/∂x at the given operating point.
Evaluated from generated code — no symbolic machinery at runtime.

This is NOT the EKF's `F`. See `discrete_jacobian`.

Named `linearize_model` rather than `linearize`: ControlSystems.jl exports
`linearize`, and ControlSystems was deliberately dropped from this package's
dependencies as name-collision surface. Re-introducing the same collision
from the other side would have been careless.
"""
function linearize_model(m::BakedModel, x::AbstractVector{<:Real},
                          u_actual::AbstractVector{<:Real},
                          d_g_rate::AbstractVector{<:Real}, t::Real)
    n = length(x)
    A = Matrix{Float64}(undef, n, n)
    m.J!(A, collect(float.(x)), param_vector(m, u_actual, d_g_rate), float(t))
    return A
end

"""
    parameter_jacobian(m::BakedModel, x, u_actual, d_g_rate, t; params = nothing)

∂f/∂θ at an operating point, optionally sliced to a subset of parameter
names. This is what a Fisher Information Matrix needs, and baking it is
what keeps `dual_control/oed_fim.jl` from dragging the symbolic stack back
into the runtime.
"""
function parameter_jacobian(m::BakedModel, x::AbstractVector{<:Real},
                             u_actual::AbstractVector{<:Real},
                             d_g_rate::AbstractVector{<:Real}, t::Real; params = nothing)
    n, np = length(x), length(m.params)
    Jp = Matrix{Float64}(undef, n, np)
    m.Jp!(Jp, collect(float.(x)), param_vector(m, u_actual, d_g_rate), float(t))
    params === nothing && return Jp
    idx = Int[]
    for s in params
        i = findfirst(==(s), m.params)
        i === nothing && throw(ArgumentError("unknown parameter $s; model has $(m.params)"))
        push!(idx, i)
    end
    return Jp[:, idx]
end

"""
    discrete_jacobian(m::BakedModel, x, u_actual, d_g_rate, t, dt; method = :fd)

`F`, the Jacobian of the discrete flow map over `dt` — what an EKF actually
needs. Three methods, and the choice is a real tradeoff rather than a
quality ranking:

- `:fd` — central differences over `advance`, 2n model evaluations. What
  `ekf.jl` does today. Its virtue is that it differentiates the ACTUAL
  numerical flow map, adaptive solver behaviour included.
- `:expm` — `exp(A·dt)` from the baked continuous Jacobian. O(1) in model
  evaluations, so it makes the EKF decisively cheaper than the UKF, which
  inverts the cost comparison documented in docs/src/estimation.md. It
  differentiates the IDEALISED continuous system; on a stiff problem with
  an adaptive solver those are not the same object.
- `:euler` — `I + A·dt`. Cheap, crude, fine only for small `dt`. Included
  for comparison, not recommended.

No default beyond `:fd` is imposed, because switching an estimator's
linearization method changes its numerical behaviour and that is a
modelling decision, not an optimization.
"""
function discrete_jacobian(m::BakedModel, x::AbstractVector{<:Real},
                            u_actual::AbstractVector{<:Real},
                            d_g_rate::AbstractVector{<:Real}, t::Real, dt::Real;
                            method::Symbol = :fd, step::Float64 = 1e-6)
    if method === :fd
        f = xx -> advance(m, xx, u_actual, d_g_rate, t, dt)
        return numerical_jacobian(f, collect(float.(x)); step = step)
    elseif method === :expm
        return exp(linearize_model(m, x, u_actual, d_g_rate, t) .* float(dt))
    elseif method === :euler
        n = length(x)
        return Matrix{Float64}(LinearAlgebra.I, n, n) .+
               linearize_model(m, x, u_actual, d_g_rate, t) .* float(dt)
    else
        throw(ArgumentError("unknown method $method; expected :fd, :expm or :euler"))
    end
end

# ── single-channel convenience shims ─────────────────────────────────
# Mirror `advance`'s scalar shim so interactive use and single-channel call
# sites stay terse. Same assertion: they refuse rather than guess on a model
# with more than one input of either kind.
for f in (:linearize_model, :parameter_jacobian)
    @eval function $f(m::BakedModel, x::AbstractVector{<:Real}, u::Real, d::Real,
                      t::Real; kwargs...)
        _assert_single_channel(m, $(QuoteNode(f)))
        return $f(m, x, Float64[u], Float64[d], t; kwargs...)
    end
end

function discrete_jacobian(m::BakedModel, x::AbstractVector{<:Real}, u::Real, d::Real,
                            t::Real, dt::Real; kwargs...)
    _assert_single_channel(m, :discrete_jacobian)
    return discrete_jacobian(m, x, Float64[u], Float64[d], t, dt; kwargs...)
end

param_vector(m::BakedModel, u::Real, d::Real) =
    (_assert_single_channel(m, :param_vector); param_vector(m, Float64[u], Float64[d]))

function _assert_single_channel(m::BakedModel, fname::Symbol)
    (length(m.control_inputs) == 1 && length(m.disturbance_inputs) == 1) ||
        throw(ArgumentError(
            "scalar $fname is single-channel only, but this model has control inputs " *
            "$(m.control_inputs) and disturbance inputs $(m.disturbance_inputs). " *
            "Pass vectors ordered per those lists."))
    return nothing
end
