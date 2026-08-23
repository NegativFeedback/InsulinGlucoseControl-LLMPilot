# ==========================================================
# GENERATED FILE — DO NOT EDIT BY HAND.
#
# Model      : bergman
# Source     : <repo>/src/models/bergman.jl
# SourceHash : ca5a585ded9d709d90b7b4df74bbfc7040e75b57919520d0fd321e8d175f8791
# Generator  : gen/generate.jl
# Julia      : 1.12.4
# MTK        : 11.37.1
#
# Regenerate with:  julia --project=gen gen/generate.jl
# Verify with:      julia --project=gen gen/check_provenance.jl
#
# Edits here are lost on regeneration. Change src/models/hovorka.jl
# instead — that file remains the source of truth.
# ==========================================================

const BERGMAN_STATES = [:X_r, :I_p, :G]
const BERGMAN_PARAMS = [:p1, :Gb, :V_G, :p2, :p3, :Ib, :n_ins, :V_I, :U_i_b, :D_g_b]
const BERGMAN_OBSERVED_NAMES = Symbol[]
const BERGMAN_INPUTS = [:U_i_b, :D_g_b]
const BERGMAN_CONTROL_INPUTS = [:U_i_b]
const BERGMAN_DISTURBANCE_INPUTS = [:D_g_b]
const BERGMAN_STATE_SCALES = Dict(:X_r => 0.001, :G => 100.0, :I_p => 10.0)
const BERGMAN_NONNEGATIVE_STATES = [:G, :X_r, :I_p]
const BERGMAN_SIMULATOR_CAPABLE = false
const BERGMAN_DESIGN_CAPABLE = true
const BERGMAN_GLUCOSE_UNITS = :mgdl
const BERGMAN_INSULIN_UNITS = :mu_per_min
const BERGMAN_MEAL_UNITS = :mg_per_min
const BERGMAN_SOURCE_HASH = "ca5a585ded9d709d90b7b4df74bbfc7040e75b57919520d0fd321e8d175f8791"
const BERGMAN_DEFAULTS = Dict(:p2 => 0.025, :Ib => 10.0, :V_I => 12.0, :n_ins => 0.09, :p1 => 0.028, :Gb => 90.0, :V_G => 117.0, :p3 => 1.3e-5)

# --- RHS: du = f(u, p, t) ---
const bergman_f! = function (ˍ₋out, ˍ₋arg1, ˍ₋arg2, t)
    #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =# @inbounds begin
            #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =#
            begin
                #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1219 =# @inbounds begin
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1215 =#
                        ˍ₋out[1] = (+)((*)((+)(ˍ₋arg1[2], (*)(-1, ˍ₋arg2[6])), ˍ₋arg2[5]), (*)((*)(-1, ˍ₋arg1[1]), ˍ₋arg2[4]))
                        ˍ₋out[2] = (+)((/)(ˍ₋arg2[9], ˍ₋arg2[8]), (*)((*)(-1, (+)(ˍ₋arg1[2], (*)(-1, ˍ₋arg2[6]))), ˍ₋arg2[7]))
                        ˍ₋out[3] = (+)((+)((/)(ˍ₋arg2[10], ˍ₋arg2[3]), (*)(ˍ₋arg1[3], (+)((*)(-1, ˍ₋arg1[1]), (*)(-1, ˍ₋arg2[1])))), (*)(ˍ₋arg2[2], ˍ₋arg2[1]))
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1217 =#
                        ˍ₋out
                    end
            end
        end
end

# --- A = ∂f/∂x (continuous-time Jacobian; NOT the discrete F) ---
const bergman_J! = function (ˍ₋out, ˍ₋arg1, ˍ₋arg2, t)
    #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =# @inbounds begin
            #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =#
            begin
                #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1219 =# @inbounds begin
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1215 =#
                        ˍ₋out[1] = (*)(-1, ˍ₋arg2[4])
                        ˍ₋out[2] = 0
                        ˍ₋out[3] = (*)(-1, ˍ₋arg1[3])
                        ˍ₋out[4] = ˍ₋arg2[5]
                        ˍ₋out[5] = (*)(-1, ˍ₋arg2[7])
                        ˍ₋out[6] = 0
                        ˍ₋out[7] = 0
                        ˍ₋out[8] = 0
                        ˍ₋out[9] = (+)((*)(-1, ˍ₋arg1[1]), (*)(-1, ˍ₋arg2[1]))
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1217 =#
                        ˍ₋out
                    end
            end
        end
end

# --- ∂f/∂θ over ALL parameters; slice for a FIM subset ---
const bergman_Jp! = function (ˍ₋out, ˍ₋arg1, ˍ₋arg2, t)
    #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =# @inbounds begin
            #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =#
            begin
                #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1219 =# @inbounds begin
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1215 =#
                        ˍ₋out[1] = 0
                        ˍ₋out[2] = 0
                        ˍ₋out[3] = (+)((*)(-1, ˍ₋arg1[3]), ˍ₋arg2[2])
                        ˍ₋out[4] = 0
                        ˍ₋out[5] = 0
                        ˍ₋out[6] = ˍ₋arg2[1]
                        ˍ₋out[7] = 0
                        ˍ₋out[8] = 0
                        ˍ₋out[9] = (/)((*)(-1, ˍ₋arg2[10]), (^)(ˍ₋arg2[3], 2))
                        ˍ₋out[10] = (*)(-1, ˍ₋arg1[1])
                        ˍ₋out[11] = 0
                        ˍ₋out[12] = 0
                        ˍ₋out[13] = (+)(ˍ₋arg1[2], (*)(-1, ˍ₋arg2[6]))
                        ˍ₋out[14] = 0
                        ˍ₋out[15] = 0
                        ˍ₋out[16] = (*)(-1, ˍ₋arg2[5])
                        ˍ₋out[17] = ˍ₋arg2[7]
                        ˍ₋out[18] = 0
                        ˍ₋out[19] = 0
                        ˍ₋out[20] = (+)((*)(-1, ˍ₋arg1[2]), ˍ₋arg2[6])
                        ˍ₋out[21] = 0
                        ˍ₋out[22] = 0
                        ˍ₋out[23] = (/)((*)(-1, ˍ₋arg2[9]), (^)(ˍ₋arg2[8], 2))
                        ˍ₋out[24] = 0
                        ˍ₋out[25] = 0
                        ˍ₋out[26] = (/)(1, ˍ₋arg2[8])
                        ˍ₋out[27] = 0
                        ˍ₋out[28] = 0
                        ˍ₋out[29] = 0
                        ˍ₋out[30] = (/)(1, ˍ₋arg2[3])
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1217 =#
                        ˍ₋out
                    end
            end
        end
end

# --- observed / eliminated variables, keyed by symbol ---
const BERGMAN_OBSERVED = (
)
