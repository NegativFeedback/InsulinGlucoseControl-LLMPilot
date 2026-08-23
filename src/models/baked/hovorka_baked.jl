# ==========================================================
# GENERATED FILE — DO NOT EDIT BY HAND.
#
# Model      : hovorka
# Source     : <repo>/src/models/hovorka.jl
# SourceHash : 3a9319edc332755192212b5f20b0ec770931a2e7d2ea662f4b2c9e9112a934ab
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

const HOVORKA_STATES = [:x3, :x2, :x1, :s2, :s1, :Q2, :Q1, :I_t, :G2, :G1]
const HOVORKA_PARAMS = [:k12, :BW, :EGP0, :F01, :VG, :ka1, :S_IT, :S_ID, :ka2, :ka3, :S_IE, :tmaxI, :VI, :ke, :tmaxG, :AG, :U_i, :D_g]
const HOVORKA_OBSERVED_NAMES = [:G_t, :U_g]
const HOVORKA_INPUTS = [:U_i, :D_g]
const HOVORKA_CONTROL_INPUTS = [:U_i]
const HOVORKA_DISTURBANCE_INPUTS = [:D_g]
const HOVORKA_STATE_SCALES = Dict(:Q2 => 100.0, :s2 => 100.0, :G2 => 100.0, :x2 => 0.001, :G1 => 100.0, :x3 => 0.01, :Q1 => 100.0, :s1 => 100.0, :I_t => 10.0, :x1 => 0.001)
const HOVORKA_NONNEGATIVE_STATES = [:Q1, :Q2, :x1, :x2, :x3, :s1, :s2, :I_t, :G1, :G2]
const HOVORKA_SIMULATOR_CAPABLE = true
const HOVORKA_DESIGN_CAPABLE = true
const HOVORKA_GLUCOSE_UNITS = :mmoll
const HOVORKA_INSULIN_UNITS = :mu_per_min
const HOVORKA_MEAL_UNITS = :mmol_per_min
const HOVORKA_SOURCE_HASH = "3a9319edc332755192212b5f20b0ec770931a2e7d2ea662f4b2c9e9112a934ab"
const HOVORKA_DEFAULTS = Dict(:AG => 0.8, :EGP0 => 0.0161, :ka3 => 0.03, :VG => 0.16, :ke => 0.138, :ka1 => 0.006, :S_ID => 0.00082, :tmaxI => 55.0, :VI => 0.12, :S_IT => 0.00512, :k12 => 0.066, :tmaxG => 40.0, :BW => 70.0, :F01 => 0.0097, :ka2 => 0.06, :S_IE => 0.052)

# --- RHS: du = f(u, p, t) ---
const hovorka_f! = function (ˍ₋out, ˍ₋arg1, ˍ₋arg2, t)
    #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =# @inbounds begin
            #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =#
            begin
                #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1219 =# @inbounds begin
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1215 =#
                        ˍ₋out[1] = (+)((*)((*)(-1, ˍ₋arg2[10]), ˍ₋arg1[1]), (*)((*)(ˍ₋arg1[8], ˍ₋arg2[11]), ˍ₋arg2[10]))
                        ˍ₋out[2] = (+)((*)((*)(-1, ˍ₋arg2[9]), ˍ₋arg1[2]), (*)((*)(ˍ₋arg1[8], ˍ₋arg2[8]), ˍ₋arg2[9]))
                        ˍ₋out[3] = (+)((*)((*)(-1, ˍ₋arg2[6]), ˍ₋arg1[3]), (*)((*)(ˍ₋arg1[8], ˍ₋arg2[7]), ˍ₋arg2[6]))
                        ˍ₋out[4] = (+)((/)(ˍ₋arg1[5], ˍ₋arg2[12]), (/)((*)(-1, ˍ₋arg1[4]), ˍ₋arg2[12]))
                        ˍ₋out[5] = (+)(ˍ₋arg2[17], (/)((*)(-1, ˍ₋arg1[5]), ˍ₋arg2[12]))
                        ˍ₋out[6] = (+)((*)(ˍ₋arg1[7], ˍ₋arg1[3]), (*)((*)(-1, ˍ₋arg1[6]), (+)(ˍ₋arg2[1], ˍ₋arg1[2])))
                        ˍ₋out[7] = (+)((+)((+)((+)(if (>=)((/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])), 9.0)
                                                (*)((*)((*)(-0.003, ˍ₋arg2[2]), ˍ₋arg2[5]), (+)(-9.0, (/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5]))))
                                            else
                                                0.0
                                            end, (/)(ˍ₋arg1[9], ˍ₋arg2[15])), (*)(ˍ₋arg1[7], (+)((*)(-1, ˍ₋arg1[3]), (/)((*)((*)(-1, ˍ₋arg2[2]), if (>=)((/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])), 4.5)
                                                            ˍ₋arg2[4]
                                                        else
                                                            (/)((*)((*)(0.2222222222222222, ˍ₋arg2[4]), ˍ₋arg1[7]), (*)(ˍ₋arg2[2], ˍ₋arg2[5]))
                                                        end), ˍ₋arg1[7])))), (*)(ˍ₋arg1[6], ˍ₋arg2[1])), (*)((*)(ˍ₋arg2[2], ˍ₋arg2[3]), (+)(1, (*)(-1, ˍ₋arg1[1]))))
                        ˍ₋out[8] = (+)((/)(ˍ₋arg1[4], (*)((*)(ˍ₋arg2[2], ˍ₋arg2[13]), ˍ₋arg2[12])), (*)((*)(-1, ˍ₋arg1[8]), ˍ₋arg2[14]))
                        ˍ₋out[9] = (+)((/)(ˍ₋arg1[10], ˍ₋arg2[15]), (/)((*)(-1, ˍ₋arg1[9]), ˍ₋arg2[15]))
                        ˍ₋out[10] = (+)((/)((*)(-1, ˍ₋arg1[10]), ˍ₋arg2[15]), (*)(ˍ₋arg2[16], ˍ₋arg2[18]))
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1217 =#
                        ˍ₋out
                    end
            end
        end
end

# --- A = ∂f/∂x (continuous-time Jacobian; NOT the discrete F) ---
const hovorka_J! = function (ˍ₋out, ˍ₋arg1, ˍ₋arg2, t)
    #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =# @inbounds begin
            #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =#
            begin
                #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1219 =# @inbounds begin
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1215 =#
                        ˍ₋out[1] = (*)(-1, ˍ₋arg2[10])
                        ˍ₋out[2] = 0
                        ˍ₋out[3] = 0
                        ˍ₋out[4] = 0
                        ˍ₋out[5] = 0
                        ˍ₋out[6] = 0
                        ˍ₋out[7] = (*)((*)(-1, ˍ₋arg2[2]), ˍ₋arg2[3])
                        ˍ₋out[8] = 0
                        ˍ₋out[9] = 0
                        ˍ₋out[10] = 0
                        ˍ₋out[11] = 0
                        ˍ₋out[12] = (*)(-1, ˍ₋arg2[9])
                        ˍ₋out[13] = 0
                        ˍ₋out[14] = 0
                        ˍ₋out[15] = 0
                        ˍ₋out[16] = (*)(-1, ˍ₋arg1[6])
                        ˍ₋out[17] = 0
                        ˍ₋out[18] = 0
                        ˍ₋out[19] = 0
                        ˍ₋out[20] = 0
                        ˍ₋out[21] = 0
                        ˍ₋out[22] = 0
                        ˍ₋out[23] = (*)(-1, ˍ₋arg2[6])
                        ˍ₋out[24] = 0
                        ˍ₋out[25] = 0
                        ˍ₋out[26] = ˍ₋arg1[7]
                        ˍ₋out[27] = (*)(-1, ˍ₋arg1[7])
                        ˍ₋out[28] = 0
                        ˍ₋out[29] = 0
                        ˍ₋out[30] = 0
                        ˍ₋out[31] = 0
                        ˍ₋out[32] = 0
                        ˍ₋out[33] = 0
                        ˍ₋out[34] = (/)(-1, ˍ₋arg2[12])
                        ˍ₋out[35] = 0
                        ˍ₋out[36] = 0
                        ˍ₋out[37] = 0
                        ˍ₋out[38] = (/)(1, (*)((*)(ˍ₋arg2[2], ˍ₋arg2[13]), ˍ₋arg2[12]))
                        ˍ₋out[39] = 0
                        ˍ₋out[40] = 0
                        ˍ₋out[41] = 0
                        ˍ₋out[42] = 0
                        ˍ₋out[43] = 0
                        ˍ₋out[44] = (/)(1, ˍ₋arg2[12])
                        ˍ₋out[45] = (/)(-1, ˍ₋arg2[12])
                        ˍ₋out[46] = 0
                        ˍ₋out[47] = 0
                        ˍ₋out[48] = 0
                        ˍ₋out[49] = 0
                        ˍ₋out[50] = 0
                        ˍ₋out[51] = 0
                        ˍ₋out[52] = 0
                        ˍ₋out[53] = 0
                        ˍ₋out[54] = 0
                        ˍ₋out[55] = 0
                        ˍ₋out[56] = (+)((*)(-1, ˍ₋arg2[1]), (*)(-1, ˍ₋arg1[2]))
                        ˍ₋out[57] = ˍ₋arg2[1]
                        ˍ₋out[58] = 0
                        ˍ₋out[59] = 0
                        ˍ₋out[60] = 0
                        ˍ₋out[61] = 0
                        ˍ₋out[62] = 0
                        ˍ₋out[63] = 0
                        ˍ₋out[64] = 0
                        ˍ₋out[65] = 0
                        ˍ₋out[66] = ˍ₋arg1[3]
                        ˍ₋out[67] = (+)((+)((+)(if (>=)((/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])), 9.0)
                                            -0.003
                                        else
                                            0
                                        end, (*)(-1, ˍ₋arg1[3])), (/)((*)((*)(-1, ˍ₋arg2[2]), if (>=)((/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])), 4.5)
                                                ˍ₋arg2[4]
                                            else
                                                (/)((*)((*)(0.2222222222222222, ˍ₋arg2[4]), ˍ₋arg1[7]), (*)(ˍ₋arg2[2], ˍ₋arg2[5]))
                                            end), ˍ₋arg1[7])), (*)(ˍ₋arg1[7], (+)((/)((*)(ˍ₋arg2[2], if (>=)((/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])), 4.5)
                                                    ˍ₋arg2[4]
                                                else
                                                    (/)((*)((*)(0.2222222222222222, ˍ₋arg2[4]), ˍ₋arg1[7]), (*)(ˍ₋arg2[2], ˍ₋arg2[5]))
                                                end), (^)(ˍ₋arg1[7], 2)), (/)((*)((*)(-1, ˍ₋arg2[2]), if (>=)((/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])), 4.5)
                                                    0
                                                else
                                                    (/)((*)(0.2222222222222222, ˍ₋arg2[4]), (*)(ˍ₋arg2[2], ˍ₋arg2[5]))
                                                end), ˍ₋arg1[7]))))
                        ˍ₋out[68] = 0
                        ˍ₋out[69] = 0
                        ˍ₋out[70] = 0
                        ˍ₋out[71] = (*)(ˍ₋arg2[11], ˍ₋arg2[10])
                        ˍ₋out[72] = (*)(ˍ₋arg2[8], ˍ₋arg2[9])
                        ˍ₋out[73] = (*)(ˍ₋arg2[7], ˍ₋arg2[6])
                        ˍ₋out[74] = 0
                        ˍ₋out[75] = 0
                        ˍ₋out[76] = 0
                        ˍ₋out[77] = 0
                        ˍ₋out[78] = (*)(-1, ˍ₋arg2[14])
                        ˍ₋out[79] = 0
                        ˍ₋out[80] = 0
                        ˍ₋out[81] = 0
                        ˍ₋out[82] = 0
                        ˍ₋out[83] = 0
                        ˍ₋out[84] = 0
                        ˍ₋out[85] = 0
                        ˍ₋out[86] = 0
                        ˍ₋out[87] = (/)(1, ˍ₋arg2[15])
                        ˍ₋out[88] = 0
                        ˍ₋out[89] = (/)(-1, ˍ₋arg2[15])
                        ˍ₋out[90] = 0
                        ˍ₋out[91] = 0
                        ˍ₋out[92] = 0
                        ˍ₋out[93] = 0
                        ˍ₋out[94] = 0
                        ˍ₋out[95] = 0
                        ˍ₋out[96] = 0
                        ˍ₋out[97] = 0
                        ˍ₋out[98] = 0
                        ˍ₋out[99] = (/)(1, ˍ₋arg2[15])
                        ˍ₋out[100] = (/)(-1, ˍ₋arg2[15])
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1217 =#
                        ˍ₋out
                    end
            end
        end
end

# --- ∂f/∂θ over ALL parameters; slice for a FIM subset ---
const hovorka_Jp! = function (ˍ₋out, ˍ₋arg1, ˍ₋arg2, t)
    #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =# @inbounds begin
            #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =#
            begin
                #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1219 =# @inbounds begin
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1215 =#
                        ˍ₋out[1] = 0
                        ˍ₋out[2] = 0
                        ˍ₋out[3] = 0
                        ˍ₋out[4] = 0
                        ˍ₋out[5] = 0
                        ˍ₋out[6] = (*)(-1, ˍ₋arg1[6])
                        ˍ₋out[7] = ˍ₋arg1[6]
                        ˍ₋out[8] = 0
                        ˍ₋out[9] = 0
                        ˍ₋out[10] = 0
                        ˍ₋out[11] = 0
                        ˍ₋out[12] = 0
                        ˍ₋out[13] = 0
                        ˍ₋out[14] = 0
                        ˍ₋out[15] = 0
                        ˍ₋out[16] = 0
                        ˍ₋out[17] = (+)((+)((+)((*)(-1, if (>=)((/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])), 4.5)
                                                ˍ₋arg2[4]
                                            else
                                                (/)((*)((*)(0.2222222222222222, ˍ₋arg2[4]), ˍ₋arg1[7]), (*)(ˍ₋arg2[2], ˍ₋arg2[5]))
                                            end), if (>=)((/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])), 9.0)
                                            (+)((/)((*)(0.003, ˍ₋arg1[7]), ˍ₋arg2[2]), (*)((*)(-0.003, ˍ₋arg2[5]), (+)(-9.0, (/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])))))
                                        else
                                            0
                                        end), (*)((*)(-1, ˍ₋arg2[2]), if (>=)((/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])), 4.5)
                                            0
                                        else
                                            (/)((*)((*)(-0.2222222222222222, ˍ₋arg2[4]), ˍ₋arg1[7]), (*)((^)(ˍ₋arg2[2], 2), ˍ₋arg2[5]))
                                        end)), (*)(ˍ₋arg2[3], (+)(1, (*)(-1, ˍ₋arg1[1]))))
                        ˍ₋out[18] = (/)((*)(-1, ˍ₋arg1[4]), (*)((*)((^)(ˍ₋arg2[2], 2), ˍ₋arg2[13]), ˍ₋arg2[12]))
                        ˍ₋out[19] = 0
                        ˍ₋out[20] = 0
                        ˍ₋out[21] = 0
                        ˍ₋out[22] = 0
                        ˍ₋out[23] = 0
                        ˍ₋out[24] = 0
                        ˍ₋out[25] = 0
                        ˍ₋out[26] = 0
                        ˍ₋out[27] = (*)(ˍ₋arg2[2], (+)(1, (*)(-1, ˍ₋arg1[1])))
                        ˍ₋out[28] = 0
                        ˍ₋out[29] = 0
                        ˍ₋out[30] = 0
                        ˍ₋out[31] = 0
                        ˍ₋out[32] = 0
                        ˍ₋out[33] = 0
                        ˍ₋out[34] = 0
                        ˍ₋out[35] = 0
                        ˍ₋out[36] = 0
                        ˍ₋out[37] = (*)((*)(-1, ˍ₋arg2[2]), if (>=)((/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])), 4.5)
                                    1
                                else
                                    (/)((*)(0.2222222222222222, ˍ₋arg1[7]), (*)(ˍ₋arg2[2], ˍ₋arg2[5]))
                                end)
                        ˍ₋out[38] = 0
                        ˍ₋out[39] = 0
                        ˍ₋out[40] = 0
                        ˍ₋out[41] = 0
                        ˍ₋out[42] = 0
                        ˍ₋out[43] = 0
                        ˍ₋out[44] = 0
                        ˍ₋out[45] = 0
                        ˍ₋out[46] = 0
                        ˍ₋out[47] = (+)(if (>=)((/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])), 9.0)
                                    (+)((/)((*)(0.003, ˍ₋arg1[7]), ˍ₋arg2[5]), (*)((*)(-0.003, ˍ₋arg2[2]), (+)(-9.0, (/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])))))
                                else
                                    0
                                end, (*)((*)(-1, ˍ₋arg2[2]), if (>=)((/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5])), 4.5)
                                        0
                                    else
                                        (/)((*)((*)(-0.2222222222222222, ˍ₋arg2[4]), ˍ₋arg1[7]), (*)(ˍ₋arg2[2], (^)(ˍ₋arg2[5], 2)))
                                    end))
                        ˍ₋out[48] = 0
                        ˍ₋out[49] = 0
                        ˍ₋out[50] = 0
                        ˍ₋out[51] = 0
                        ˍ₋out[52] = 0
                        ˍ₋out[53] = (+)((*)(-1, ˍ₋arg1[3]), (*)(ˍ₋arg1[8], ˍ₋arg2[7]))
                        ˍ₋out[54] = 0
                        ˍ₋out[55] = 0
                        ˍ₋out[56] = 0
                        ˍ₋out[57] = 0
                        ˍ₋out[58] = 0
                        ˍ₋out[59] = 0
                        ˍ₋out[60] = 0
                        ˍ₋out[61] = 0
                        ˍ₋out[62] = 0
                        ˍ₋out[63] = (*)(ˍ₋arg1[8], ˍ₋arg2[6])
                        ˍ₋out[64] = 0
                        ˍ₋out[65] = 0
                        ˍ₋out[66] = 0
                        ˍ₋out[67] = 0
                        ˍ₋out[68] = 0
                        ˍ₋out[69] = 0
                        ˍ₋out[70] = 0
                        ˍ₋out[71] = 0
                        ˍ₋out[72] = (*)(ˍ₋arg1[8], ˍ₋arg2[9])
                        ˍ₋out[73] = 0
                        ˍ₋out[74] = 0
                        ˍ₋out[75] = 0
                        ˍ₋out[76] = 0
                        ˍ₋out[77] = 0
                        ˍ₋out[78] = 0
                        ˍ₋out[79] = 0
                        ˍ₋out[80] = 0
                        ˍ₋out[81] = 0
                        ˍ₋out[82] = (+)((*)(-1, ˍ₋arg1[2]), (*)(ˍ₋arg1[8], ˍ₋arg2[8]))
                        ˍ₋out[83] = 0
                        ˍ₋out[84] = 0
                        ˍ₋out[85] = 0
                        ˍ₋out[86] = 0
                        ˍ₋out[87] = 0
                        ˍ₋out[88] = 0
                        ˍ₋out[89] = 0
                        ˍ₋out[90] = 0
                        ˍ₋out[91] = (+)((*)(-1, ˍ₋arg1[1]), (*)(ˍ₋arg1[8], ˍ₋arg2[11]))
                        ˍ₋out[92] = 0
                        ˍ₋out[93] = 0
                        ˍ₋out[94] = 0
                        ˍ₋out[95] = 0
                        ˍ₋out[96] = 0
                        ˍ₋out[97] = 0
                        ˍ₋out[98] = 0
                        ˍ₋out[99] = 0
                        ˍ₋out[100] = 0
                        ˍ₋out[101] = (*)(ˍ₋arg1[8], ˍ₋arg2[10])
                        ˍ₋out[102] = 0
                        ˍ₋out[103] = 0
                        ˍ₋out[104] = 0
                        ˍ₋out[105] = 0
                        ˍ₋out[106] = 0
                        ˍ₋out[107] = 0
                        ˍ₋out[108] = 0
                        ˍ₋out[109] = 0
                        ˍ₋out[110] = 0
                        ˍ₋out[111] = 0
                        ˍ₋out[112] = 0
                        ˍ₋out[113] = 0
                        ˍ₋out[114] = (+)((/)((*)(-1, ˍ₋arg1[5]), (^)(ˍ₋arg2[12], 2)), (/)(ˍ₋arg1[4], (^)(ˍ₋arg2[12], 2)))
                        ˍ₋out[115] = (/)(ˍ₋arg1[5], (^)(ˍ₋arg2[12], 2))
                        ˍ₋out[116] = 0
                        ˍ₋out[117] = 0
                        ˍ₋out[118] = (/)((*)(-1, ˍ₋arg1[4]), (*)((*)(ˍ₋arg2[2], ˍ₋arg2[13]), (^)(ˍ₋arg2[12], 2)))
                        ˍ₋out[119] = 0
                        ˍ₋out[120] = 0
                        ˍ₋out[121] = 0
                        ˍ₋out[122] = 0
                        ˍ₋out[123] = 0
                        ˍ₋out[124] = 0
                        ˍ₋out[125] = 0
                        ˍ₋out[126] = 0
                        ˍ₋out[127] = 0
                        ˍ₋out[128] = (/)((*)(-1, ˍ₋arg1[4]), (*)((*)(ˍ₋arg2[2], (^)(ˍ₋arg2[13], 2)), ˍ₋arg2[12]))
                        ˍ₋out[129] = 0
                        ˍ₋out[130] = 0
                        ˍ₋out[131] = 0
                        ˍ₋out[132] = 0
                        ˍ₋out[133] = 0
                        ˍ₋out[134] = 0
                        ˍ₋out[135] = 0
                        ˍ₋out[136] = 0
                        ˍ₋out[137] = 0
                        ˍ₋out[138] = (*)(-1, ˍ₋arg1[8])
                        ˍ₋out[139] = 0
                        ˍ₋out[140] = 0
                        ˍ₋out[141] = 0
                        ˍ₋out[142] = 0
                        ˍ₋out[143] = 0
                        ˍ₋out[144] = 0
                        ˍ₋out[145] = 0
                        ˍ₋out[146] = 0
                        ˍ₋out[147] = (/)((*)(-1, ˍ₋arg1[9]), (^)(ˍ₋arg2[15], 2))
                        ˍ₋out[148] = 0
                        ˍ₋out[149] = (+)((/)((*)(-1, ˍ₋arg1[10]), (^)(ˍ₋arg2[15], 2)), (/)(ˍ₋arg1[9], (^)(ˍ₋arg2[15], 2)))
                        ˍ₋out[150] = (/)(ˍ₋arg1[10], (^)(ˍ₋arg2[15], 2))
                        ˍ₋out[151] = 0
                        ˍ₋out[152] = 0
                        ˍ₋out[153] = 0
                        ˍ₋out[154] = 0
                        ˍ₋out[155] = 0
                        ˍ₋out[156] = 0
                        ˍ₋out[157] = 0
                        ˍ₋out[158] = 0
                        ˍ₋out[159] = 0
                        ˍ₋out[160] = ˍ₋arg2[18]
                        ˍ₋out[161] = 0
                        ˍ₋out[162] = 0
                        ˍ₋out[163] = 0
                        ˍ₋out[164] = 0
                        ˍ₋out[165] = 1
                        ˍ₋out[166] = 0
                        ˍ₋out[167] = 0
                        ˍ₋out[168] = 0
                        ˍ₋out[169] = 0
                        ˍ₋out[170] = 0
                        ˍ₋out[171] = 0
                        ˍ₋out[172] = 0
                        ˍ₋out[173] = 0
                        ˍ₋out[174] = 0
                        ˍ₋out[175] = 0
                        ˍ₋out[176] = 0
                        ˍ₋out[177] = 0
                        ˍ₋out[178] = 0
                        ˍ₋out[179] = 0
                        ˍ₋out[180] = ˍ₋arg2[16]
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1217 =#
                        ˍ₋out
                    end
            end
        end
end

# --- observed / eliminated variables, keyed by symbol ---
const HOVORKA_OBSERVED = (
    G_t = function (ˍ₋arg1, ˍ₋arg2, t)
    #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:170 =# @inbounds begin
            #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:170 =#
            begin
                (/)(ˍ₋arg1[7], (*)(ˍ₋arg2[2], ˍ₋arg2[5]))
            end
        end
end,
    U_g = function (ˍ₋arg1, ˍ₋arg2, t)
    #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:170 =# @inbounds begin
            #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:170 =#
            begin
                (/)(ˍ₋arg1[9], ˍ₋arg2[15])
            end
        end
end,
)
