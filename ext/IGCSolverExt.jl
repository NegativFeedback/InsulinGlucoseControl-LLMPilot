# ext/IGCSolverExt.jl — adaptive numerics, as a soft dependency.
#
# Loads on `using OrdinaryDiffEq`. The core's `RK4Integrator` is fixed-step
# and dependency-free, which is what makes a `--trim`ed C library and
# deterministic hardware-in-the-loop timing possible. `SolverIntegrator`
# trades that for adaptive, stiff-capable numerics, and therefore belongs
# here rather than in the compiled runtime.
#
# The STRUCT stays in the core so a caller can name the integrator without
# this extension; only the `advance` method that calls `solve` lives here.
module IGCSolverExt

using OrdinaryDiffEq
using InsulinGlucoseControl

import InsulinGlucoseControl: advance, BakedModel, SolverIntegrator

function advance(m::BakedModel{P,<:SolverIntegrator}, x::AbstractVector{<:Real},
                  u_actual::AbstractVector{<:Real}, d_g_rate::AbstractVector{<:Real},
                  t::Real, dt::Real) where {P}
    p = InsulinGlucoseControl.param_vector(m, u_actual, d_g_rate)
    prob = ODEProblem(m.f!, collect(float.(x)), (float(t), float(t) + float(dt)), p)
    sol = solve(prob, m.integrator.alg; save_everystep = false, save_start = false)
    return collect(sol.u[end])
end

end # module
