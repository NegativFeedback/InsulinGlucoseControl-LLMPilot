# src/api/native.jl
#
# The native user surface: Julia directly, and Python via PythonCall /
# juliacall, which needs no adapter of its own — `juliacall` maps Python
# lists and dicts onto Julia types already, so Python is this route with a
# different caller, not a third route.
#
# Everything here is deliberately thin. Marshalling is close to the
# identity because the caller already speaks Julia types; the work is
# validation, and that is delegated to api/validation.jl so the C route
# runs the same checks. See that file for why the split is by
# responsibility rather than by route.
#
# WHAT BELONGS HERE: entry points a user calls. Not everything the package
# can do. The surface is deliberately small — a user surface is a promise
# about stability, and this codebase's interfaces are still moving (the
# `measure` return type changed recently; MHE/FIE state shapes are
# unsettled; the insulin budget constraint is unimplemented). Every entry
# point added now is one that has to be versioned through those changes.
# Add to this file when something has stopped moving, not before.

#
# STATUS 2026-08-04: the JULIA path works and is tested (test/test_api.jl).
# The PYTHON path is a PLAN, not a feature — PythonCall/juliacall is not a
# dependency, no wrapper exists, and nothing is tested. Calling these from
# Python would work in principle via juliacall today, but nobody has done
# it and no example exists.

"""
    api_advance(model, x, u_actual, d_g_rate, t, dt) -> Vector{Float64}

Advance the plant one step. Validated wrapper over `advance`.

Works against any `AbstractModel`, so `HovorkaModel` (live symbolic) and
`BakedModel` (generated) are interchangeable here — which is the point of
keeping both paths.
"""
function api_advance(model, x, u_actual, d_g_rate, t, dt)
    validate_model_capability(model; simulator = true)
    xv = validate_state_vector(x, model)
    uf = validate_insulin_rate(u_actual)
    df = validate_disturbance_rate(d_g_rate)
    dtf = validate_timestep(dt)
    return advance(model, xv, uf, df, Float64(t), dtf)
end

"""
    api_observable(model, sym, x) -> Float64

Read an observable — a true state or an eliminated variable — by name.
"""
function api_observable(model, sym::Symbol, x)
    xv = validate_state_vector(x, model)
    return observable_value(model, sym, xv)
end

"""
    api_linearize(model, x, u_actual, d_g_rate, t) -> Matrix{Float64}

Continuous-time A = ∂f/∂x at an operating point.

Only defined for models that can produce it analytically — currently
`BakedModel`. For a live-symbolic model the honest answer is to go through
`api_discrete_jacobian` with `:fd`, which is what the EKF does; deriving A
symbolically at runtime is a different capability and is not wired here.
"""
function api_linearize(model::BakedModel, x, u_actual, d_g_rate, t)
    xv = validate_state_vector(x, model)
    uf = validate_insulin_rate(u_actual)
    df = validate_disturbance_rate(d_g_rate)
    return linearize_model(model, xv, uf, df, Float64(t))
end

"""
    api_discrete_jacobian(model, x, u_actual, d_g_rate, t, dt; method = :fd)

`F` for the discrete flow map over `dt`. `method` is `:fd`, `:expm` or
`:euler` — see `discrete_jacobian` for the tradeoff, which is real and not
a quality ranking.
"""
function api_discrete_jacobian(model::BakedModel, x, u_actual, d_g_rate, t, dt;
                                method::Symbol = :fd)
    xv = validate_state_vector(x, model)
    uf = validate_insulin_rate(u_actual)
    df = validate_disturbance_rate(d_g_rate)
    dtf = validate_timestep(dt)
    return discrete_jacobian(model, xv, uf, df, Float64(t), dtf; method = method)
end

"""
    api_parameter_jacobian(model, x, u_actual, d_g_rate, t; params = nothing)

∂f/∂θ, optionally sliced to named parameters. The sensitivities a Fisher
Information Matrix is built from.
"""
function api_parameter_jacobian(model::BakedModel, x, u_actual, d_g_rate, t;
                                 params = nothing)
    xv = validate_state_vector(x, model)
    uf = validate_insulin_rate(u_actual)
    df = validate_disturbance_rate(d_g_rate)
    return parameter_jacobian(model, xv, uf, df, Float64(t); params = params)
end

"""
    api_state_names(model)  ->  Vector{Symbol}
    api_observable_names(model) -> Vector{Symbol}

Introspection. Exposed because a caller crossing a language boundary has no
other way to learn the state ordering, and guessing it is the single most
likely way to get silently wrong answers.
"""
api_state_names(model) = state_names(model)
"""
    api_observable_names(model) -> Vector{Symbol}

Every observable a model can produce, for a caller that cannot introspect
the model object. The API counterpart of `observable_names`.
"""
api_observable_names(model) = observable_names(model)
