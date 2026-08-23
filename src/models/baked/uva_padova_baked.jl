# ==========================================================
# GENERATED FILE — DO NOT EDIT BY HAND.
#
# Model      : uva_padova
# Source     : <repo>/src/models/uva_padova.jl
# SourceHash : f04764fa28ab46df15f6e8e38e5a739350cafaed8afb3bcfbfbeba637df9a4ba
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

const UVA_PADOVA_STATES = [:X_u, :Qsto2, :Qsto1, :Qgut, :Isc2, :Isc1, :Ip_u, :Il, :I_d, :I_1, :Gt, :Gp]
const UVA_PADOVA_PARAMS = [:V_Gu, :V_Iu, :k_2, :F_cns, :k_abs, :f_bio, :BW_u, :kp_3, :kp_2, :kp_1, :k_1, :V_mx, :V_m0, :K_m0, :m_1, :m_2, :k_a1, :k_a2, :m_4, :k_i, :k_p, :k_d, :k_max, :U_i_u, :D_g_u]
const UVA_PADOVA_OBSERVED_NAMES = [:I_u, :G_u]
const UVA_PADOVA_INPUTS = [:U_i_u, :D_g_u]
const UVA_PADOVA_CONTROL_INPUTS = [:U_i_u]
const UVA_PADOVA_DISTURBANCE_INPUTS = [:D_g_u]
const UVA_PADOVA_STATE_SCALES = Dict(:Qsto2 => 10000.0, :Gt => 100.0, :I_1 => 100.0, :Il => 1.0, :Qsto1 => 10000.0, :Qgut => 10000.0, :I_d => 100.0, :Gp => 100.0, :Isc1 => 100.0, :X_u => 100.0, :Ip_u => 1.0, :Isc2 => 100.0)
const UVA_PADOVA_NONNEGATIVE_STATES = [:Gp, :Gt, :Il, :Ip_u, :I_1, :I_d, :X_u, :Isc1, :Isc2, :Qsto1, :Qsto2, :Qgut]
const UVA_PADOVA_SIMULATOR_CAPABLE = true
const UVA_PADOVA_DESIGN_CAPABLE = true
const UVA_PADOVA_GLUCOSE_UNITS = :mgdl
const UVA_PADOVA_INSULIN_UNITS = :pmol_per_kg_min
const UVA_PADOVA_MEAL_UNITS = :mg_per_min
const UVA_PADOVA_SOURCE_HASH = "f04764fa28ab46df15f6e8e38e5a739350cafaed8afb3bcfbfbeba637df9a4ba"
const UVA_PADOVA_DEFAULTS = Dict(:K_m0 => 225.59, :k_a1 => 0.0018, :V_Gu => 1.88, :k_max => 0.0558, :V_m0 => 2.5, :kp_1 => 2.7, :k_i => 0.0079, :k_d => 0.0164, :k_p => 0.0331, :BW_u => 70.0, :kp_3 => 0.009, :kp_2 => 0.0021, :V_mx => 0.047, :k_2 => 0.079, :m_4 => 0.194, :m_1 => 0.19, :F_cns => 1.0, :f_bio => 0.9, :k_a2 => 0.0182, :V_Iu => 0.05, :k_1 => 0.065, :k_abs => 0.057, :m_2 => 0.484)

# --- RHS: du = f(u, p, t) ---
const uva_padova_f! = function (ˍ₋out, ˍ₋arg1, ˍ₋arg2, t)
    #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =# @inbounds begin
            #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =#
            begin
                #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1219 =# @inbounds begin
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1215 =#
                        ˍ₋out[1] = (+)((/)((*)(ˍ₋arg1[7], ˍ₋arg2[21]), ˍ₋arg2[2]), (*)((*)(-1, ˍ₋arg1[1]), ˍ₋arg2[21]))
                        ˍ₋out[2] = (+)((*)(ˍ₋arg1[3], ˍ₋arg2[23]), (*)((*)(-1, ˍ₋arg1[2]), ˍ₋arg2[23]))
                        ˍ₋out[3] = (+)(ˍ₋arg2[25], (*)((*)(-1, ˍ₋arg1[3]), ˍ₋arg2[23]))
                        ˍ₋out[4] = (+)((*)((*)(-1, ˍ₋arg1[4]), ˍ₋arg2[5]), (*)(ˍ₋arg1[2], ˍ₋arg2[23]))
                        ˍ₋out[5] = (+)((*)(ˍ₋arg1[6], ˍ₋arg2[22]), (*)((*)(-1, ˍ₋arg1[5]), ˍ₋arg2[18]))
                        ˍ₋out[6] = (+)(ˍ₋arg2[24], (*)(ˍ₋arg1[6], (+)((*)(-1, ˍ₋arg2[17]), (*)(-1, ˍ₋arg2[22]))))
                        ˍ₋out[7] = (+)((+)((+)((*)(ˍ₋arg1[8], ˍ₋arg2[15]), (*)(ˍ₋arg1[7], (+)((*)(-1, ˍ₋arg2[16]), (*)(-1, ˍ₋arg2[19])))), (*)(ˍ₋arg1[6], ˍ₋arg2[17])), (*)(ˍ₋arg1[5], ˍ₋arg2[18]))
                        ˍ₋out[8] = (+)((*)((*)(-1, ˍ₋arg1[8]), ˍ₋arg2[15]), (*)(ˍ₋arg1[7], ˍ₋arg2[16]))
                        ˍ₋out[9] = (*)((*)(-1, (+)((*)(-1, ˍ₋arg1[10]), ˍ₋arg1[9])), ˍ₋arg2[20])
                        ˍ₋out[10] = (*)((*)(-1, (+)(ˍ₋arg1[10], (/)((*)(-1, ˍ₋arg1[7]), ˍ₋arg2[2]))), ˍ₋arg2[20])
                        ˍ₋out[11] = (+)((+)((/)((*)(ˍ₋arg1[11], (+)((*)(-1, ˍ₋arg2[13]), (*)((*)(-1, ˍ₋arg2[12]), ˍ₋arg1[1]))), (+)(ˍ₋arg1[11], ˍ₋arg2[14])), (*)(ˍ₋arg1[12], ˍ₋arg2[11])), (*)((*)(-1, ˍ₋arg1[11]), ˍ₋arg2[3]))
                        ˍ₋out[12] = (+)((+)((+)((+)((*)(-1, ˍ₋arg2[4]), if (<)(0.0, (+)((+)(ˍ₋arg2[10], (*)((*)(-1, ˍ₋arg1[12]), ˍ₋arg2[9])), (*)((*)(-1, ˍ₋arg1[9]), ˍ₋arg2[8])))
                                                (+)((+)(ˍ₋arg2[10], (*)((*)(-1, ˍ₋arg1[12]), ˍ₋arg2[9])), (*)((*)(-1, ˍ₋arg1[9]), ˍ₋arg2[8]))
                                            else
                                                0.0
                                            end), (/)((*)((*)(ˍ₋arg1[4], ˍ₋arg2[6]), ˍ₋arg2[5]), ˍ₋arg2[7])), (*)((*)(-1, ˍ₋arg1[12]), ˍ₋arg2[11])), (*)(ˍ₋arg1[11], ˍ₋arg2[3]))
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1217 =#
                        ˍ₋out
                    end
            end
        end
end

# --- A = ∂f/∂x (continuous-time Jacobian; NOT the discrete F) ---
const uva_padova_J! = function (ˍ₋out, ˍ₋arg1, ˍ₋arg2, t)
    #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =# @inbounds begin
            #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:410 =#
            begin
                #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1219 =# @inbounds begin
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1215 =#
                        ˍ₋out[1] = (*)(-1, ˍ₋arg2[21])
                        ˍ₋out[2] = 0
                        ˍ₋out[3] = 0
                        ˍ₋out[4] = 0
                        ˍ₋out[5] = 0
                        ˍ₋out[6] = 0
                        ˍ₋out[7] = 0
                        ˍ₋out[8] = 0
                        ˍ₋out[9] = 0
                        ˍ₋out[10] = 0
                        ˍ₋out[11] = (/)((*)((*)(-1, ˍ₋arg1[11]), ˍ₋arg2[12]), (+)(ˍ₋arg1[11], ˍ₋arg2[14]))
                        ˍ₋out[12] = 0
                        ˍ₋out[13] = 0
                        ˍ₋out[14] = (*)(-1, ˍ₋arg2[23])
                        ˍ₋out[15] = 0
                        ˍ₋out[16] = ˍ₋arg2[23]
                        ˍ₋out[17] = 0
                        ˍ₋out[18] = 0
                        ˍ₋out[19] = 0
                        ˍ₋out[20] = 0
                        ˍ₋out[21] = 0
                        ˍ₋out[22] = 0
                        ˍ₋out[23] = 0
                        ˍ₋out[24] = 0
                        ˍ₋out[25] = 0
                        ˍ₋out[26] = ˍ₋arg2[23]
                        ˍ₋out[27] = (*)(-1, ˍ₋arg2[23])
                        ˍ₋out[28] = 0
                        ˍ₋out[29] = 0
                        ˍ₋out[30] = 0
                        ˍ₋out[31] = 0
                        ˍ₋out[32] = 0
                        ˍ₋out[33] = 0
                        ˍ₋out[34] = 0
                        ˍ₋out[35] = 0
                        ˍ₋out[36] = 0
                        ˍ₋out[37] = 0
                        ˍ₋out[38] = 0
                        ˍ₋out[39] = 0
                        ˍ₋out[40] = (*)(-1, ˍ₋arg2[5])
                        ˍ₋out[41] = 0
                        ˍ₋out[42] = 0
                        ˍ₋out[43] = 0
                        ˍ₋out[44] = 0
                        ˍ₋out[45] = 0
                        ˍ₋out[46] = 0
                        ˍ₋out[47] = 0
                        ˍ₋out[48] = (/)((*)(ˍ₋arg2[6], ˍ₋arg2[5]), ˍ₋arg2[7])
                        ˍ₋out[49] = 0
                        ˍ₋out[50] = 0
                        ˍ₋out[51] = 0
                        ˍ₋out[52] = 0
                        ˍ₋out[53] = (*)(-1, ˍ₋arg2[18])
                        ˍ₋out[54] = 0
                        ˍ₋out[55] = ˍ₋arg2[18]
                        ˍ₋out[56] = 0
                        ˍ₋out[57] = 0
                        ˍ₋out[58] = 0
                        ˍ₋out[59] = 0
                        ˍ₋out[60] = 0
                        ˍ₋out[61] = 0
                        ˍ₋out[62] = 0
                        ˍ₋out[63] = 0
                        ˍ₋out[64] = 0
                        ˍ₋out[65] = ˍ₋arg2[22]
                        ˍ₋out[66] = (+)((*)(-1, ˍ₋arg2[17]), (*)(-1, ˍ₋arg2[22]))
                        ˍ₋out[67] = ˍ₋arg2[17]
                        ˍ₋out[68] = 0
                        ˍ₋out[69] = 0
                        ˍ₋out[70] = 0
                        ˍ₋out[71] = 0
                        ˍ₋out[72] = 0
                        ˍ₋out[73] = (/)(ˍ₋arg2[21], ˍ₋arg2[2])
                        ˍ₋out[74] = 0
                        ˍ₋out[75] = 0
                        ˍ₋out[76] = 0
                        ˍ₋out[77] = 0
                        ˍ₋out[78] = 0
                        ˍ₋out[79] = (+)((*)(-1, ˍ₋arg2[16]), (*)(-1, ˍ₋arg2[19]))
                        ˍ₋out[80] = ˍ₋arg2[16]
                        ˍ₋out[81] = 0
                        ˍ₋out[82] = (/)(ˍ₋arg2[20], ˍ₋arg2[2])
                        ˍ₋out[83] = 0
                        ˍ₋out[84] = 0
                        ˍ₋out[85] = 0
                        ˍ₋out[86] = 0
                        ˍ₋out[87] = 0
                        ˍ₋out[88] = 0
                        ˍ₋out[89] = 0
                        ˍ₋out[90] = 0
                        ˍ₋out[91] = ˍ₋arg2[15]
                        ˍ₋out[92] = (*)(-1, ˍ₋arg2[15])
                        ˍ₋out[93] = 0
                        ˍ₋out[94] = 0
                        ˍ₋out[95] = 0
                        ˍ₋out[96] = 0
                        ˍ₋out[97] = 0
                        ˍ₋out[98] = 0
                        ˍ₋out[99] = 0
                        ˍ₋out[100] = 0
                        ˍ₋out[101] = 0
                        ˍ₋out[102] = 0
                        ˍ₋out[103] = 0
                        ˍ₋out[104] = 0
                        ˍ₋out[105] = (*)(-1, ˍ₋arg2[20])
                        ˍ₋out[106] = 0
                        ˍ₋out[107] = 0
                        ˍ₋out[108] = if (<)(0.0, (+)((+)(ˍ₋arg2[10], (*)((*)(-1, ˍ₋arg1[12]), ˍ₋arg2[9])), (*)((*)(-1, ˍ₋arg1[9]), ˍ₋arg2[8])))
                                (*)(-1, ˍ₋arg2[8])
                            else
                                0
                            end
                        ˍ₋out[109] = 0
                        ˍ₋out[110] = 0
                        ˍ₋out[111] = 0
                        ˍ₋out[112] = 0
                        ˍ₋out[113] = 0
                        ˍ₋out[114] = 0
                        ˍ₋out[115] = 0
                        ˍ₋out[116] = 0
                        ˍ₋out[117] = ˍ₋arg2[20]
                        ˍ₋out[118] = (*)(-1, ˍ₋arg2[20])
                        ˍ₋out[119] = 0
                        ˍ₋out[120] = 0
                        ˍ₋out[121] = 0
                        ˍ₋out[122] = 0
                        ˍ₋out[123] = 0
                        ˍ₋out[124] = 0
                        ˍ₋out[125] = 0
                        ˍ₋out[126] = 0
                        ˍ₋out[127] = 0
                        ˍ₋out[128] = 0
                        ˍ₋out[129] = 0
                        ˍ₋out[130] = 0
                        ˍ₋out[131] = (+)((+)((*)(-1, ˍ₋arg2[3]), (/)((+)((*)(-1, ˍ₋arg2[13]), (*)((*)(-1, ˍ₋arg2[12]), ˍ₋arg1[1])), (+)(ˍ₋arg1[11], ˍ₋arg2[14]))), (/)((*)((*)(-1, ˍ₋arg1[11]), (+)((*)(-1, ˍ₋arg2[13]), (*)((*)(-1, ˍ₋arg2[12]), ˍ₋arg1[1]))), (^)((+)(ˍ₋arg1[11], ˍ₋arg2[14]), 2)))
                        ˍ₋out[132] = ˍ₋arg2[3]
                        ˍ₋out[133] = 0
                        ˍ₋out[134] = 0
                        ˍ₋out[135] = 0
                        ˍ₋out[136] = 0
                        ˍ₋out[137] = 0
                        ˍ₋out[138] = 0
                        ˍ₋out[139] = 0
                        ˍ₋out[140] = 0
                        ˍ₋out[141] = 0
                        ˍ₋out[142] = 0
                        ˍ₋out[143] = ˍ₋arg2[11]
                        ˍ₋out[144] = (+)(if (<)(0.0, (+)((+)(ˍ₋arg2[10], (*)((*)(-1, ˍ₋arg1[12]), ˍ₋arg2[9])), (*)((*)(-1, ˍ₋arg1[9]), ˍ₋arg2[8])))
                                    (*)(-1, ˍ₋arg2[9])
                                else
                                    0
                                end, (*)(-1, ˍ₋arg2[11]))
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1217 =#
                        ˍ₋out
                    end
            end
        end
end

# --- ∂f/∂θ over ALL parameters; slice for a FIM subset ---
const uva_padova_Jp! = function (ˍ₋out, ˍ₋arg1, ˍ₋arg2, t)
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
                        ˍ₋out[6] = 0
                        ˍ₋out[7] = 0
                        ˍ₋out[8] = 0
                        ˍ₋out[9] = 0
                        ˍ₋out[10] = 0
                        ˍ₋out[11] = 0
                        ˍ₋out[12] = 0
                        ˍ₋out[13] = (/)((*)((*)(-1, ˍ₋arg1[7]), ˍ₋arg2[21]), (^)(ˍ₋arg2[2], 2))
                        ˍ₋out[14] = 0
                        ˍ₋out[15] = 0
                        ˍ₋out[16] = 0
                        ˍ₋out[17] = 0
                        ˍ₋out[18] = 0
                        ˍ₋out[19] = 0
                        ˍ₋out[20] = 0
                        ˍ₋out[21] = 0
                        ˍ₋out[22] = (/)((*)((*)(-1, ˍ₋arg1[7]), ˍ₋arg2[20]), (^)(ˍ₋arg2[2], 2))
                        ˍ₋out[23] = 0
                        ˍ₋out[24] = 0
                        ˍ₋out[25] = 0
                        ˍ₋out[26] = 0
                        ˍ₋out[27] = 0
                        ˍ₋out[28] = 0
                        ˍ₋out[29] = 0
                        ˍ₋out[30] = 0
                        ˍ₋out[31] = 0
                        ˍ₋out[32] = 0
                        ˍ₋out[33] = 0
                        ˍ₋out[34] = 0
                        ˍ₋out[35] = (*)(-1, ˍ₋arg1[11])
                        ˍ₋out[36] = ˍ₋arg1[11]
                        ˍ₋out[37] = 0
                        ˍ₋out[38] = 0
                        ˍ₋out[39] = 0
                        ˍ₋out[40] = 0
                        ˍ₋out[41] = 0
                        ˍ₋out[42] = 0
                        ˍ₋out[43] = 0
                        ˍ₋out[44] = 0
                        ˍ₋out[45] = 0
                        ˍ₋out[46] = 0
                        ˍ₋out[47] = 0
                        ˍ₋out[48] = -1
                        ˍ₋out[49] = 0
                        ˍ₋out[50] = 0
                        ˍ₋out[51] = 0
                        ˍ₋out[52] = (*)(-1, ˍ₋arg1[4])
                        ˍ₋out[53] = 0
                        ˍ₋out[54] = 0
                        ˍ₋out[55] = 0
                        ˍ₋out[56] = 0
                        ˍ₋out[57] = 0
                        ˍ₋out[58] = 0
                        ˍ₋out[59] = 0
                        ˍ₋out[60] = (/)((*)(ˍ₋arg1[4], ˍ₋arg2[6]), ˍ₋arg2[7])
                        ˍ₋out[61] = 0
                        ˍ₋out[62] = 0
                        ˍ₋out[63] = 0
                        ˍ₋out[64] = 0
                        ˍ₋out[65] = 0
                        ˍ₋out[66] = 0
                        ˍ₋out[67] = 0
                        ˍ₋out[68] = 0
                        ˍ₋out[69] = 0
                        ˍ₋out[70] = 0
                        ˍ₋out[71] = 0
                        ˍ₋out[72] = (/)((*)(ˍ₋arg1[4], ˍ₋arg2[5]), ˍ₋arg2[7])
                        ˍ₋out[73] = 0
                        ˍ₋out[74] = 0
                        ˍ₋out[75] = 0
                        ˍ₋out[76] = 0
                        ˍ₋out[77] = 0
                        ˍ₋out[78] = 0
                        ˍ₋out[79] = 0
                        ˍ₋out[80] = 0
                        ˍ₋out[81] = 0
                        ˍ₋out[82] = 0
                        ˍ₋out[83] = 0
                        ˍ₋out[84] = (/)((*)((*)((*)(-1, ˍ₋arg1[4]), ˍ₋arg2[6]), ˍ₋arg2[5]), (^)(ˍ₋arg2[7], 2))
                        ˍ₋out[85] = 0
                        ˍ₋out[86] = 0
                        ˍ₋out[87] = 0
                        ˍ₋out[88] = 0
                        ˍ₋out[89] = 0
                        ˍ₋out[90] = 0
                        ˍ₋out[91] = 0
                        ˍ₋out[92] = 0
                        ˍ₋out[93] = 0
                        ˍ₋out[94] = 0
                        ˍ₋out[95] = 0
                        ˍ₋out[96] = if (<)(0.0, (+)((+)(ˍ₋arg2[10], (*)((*)(-1, ˍ₋arg1[12]), ˍ₋arg2[9])), (*)((*)(-1, ˍ₋arg1[9]), ˍ₋arg2[8])))
                                (*)(-1, ˍ₋arg1[9])
                            else
                                0
                            end
                        ˍ₋out[97] = 0
                        ˍ₋out[98] = 0
                        ˍ₋out[99] = 0
                        ˍ₋out[100] = 0
                        ˍ₋out[101] = 0
                        ˍ₋out[102] = 0
                        ˍ₋out[103] = 0
                        ˍ₋out[104] = 0
                        ˍ₋out[105] = 0
                        ˍ₋out[106] = 0
                        ˍ₋out[107] = 0
                        ˍ₋out[108] = if (<)(0.0, (+)((+)(ˍ₋arg2[10], (*)((*)(-1, ˍ₋arg1[12]), ˍ₋arg2[9])), (*)((*)(-1, ˍ₋arg1[9]), ˍ₋arg2[8])))
                                (*)(-1, ˍ₋arg1[12])
                            else
                                0
                            end
                        ˍ₋out[109] = 0
                        ˍ₋out[110] = 0
                        ˍ₋out[111] = 0
                        ˍ₋out[112] = 0
                        ˍ₋out[113] = 0
                        ˍ₋out[114] = 0
                        ˍ₋out[115] = 0
                        ˍ₋out[116] = 0
                        ˍ₋out[117] = 0
                        ˍ₋out[118] = 0
                        ˍ₋out[119] = 0
                        ˍ₋out[120] = if (<)(0.0, (+)((+)(ˍ₋arg2[10], (*)((*)(-1, ˍ₋arg1[12]), ˍ₋arg2[9])), (*)((*)(-1, ˍ₋arg1[9]), ˍ₋arg2[8])))
                                1
                            else
                                0
                            end
                        ˍ₋out[121] = 0
                        ˍ₋out[122] = 0
                        ˍ₋out[123] = 0
                        ˍ₋out[124] = 0
                        ˍ₋out[125] = 0
                        ˍ₋out[126] = 0
                        ˍ₋out[127] = 0
                        ˍ₋out[128] = 0
                        ˍ₋out[129] = 0
                        ˍ₋out[130] = 0
                        ˍ₋out[131] = ˍ₋arg1[12]
                        ˍ₋out[132] = (*)(-1, ˍ₋arg1[12])
                        ˍ₋out[133] = 0
                        ˍ₋out[134] = 0
                        ˍ₋out[135] = 0
                        ˍ₋out[136] = 0
                        ˍ₋out[137] = 0
                        ˍ₋out[138] = 0
                        ˍ₋out[139] = 0
                        ˍ₋out[140] = 0
                        ˍ₋out[141] = 0
                        ˍ₋out[142] = 0
                        ˍ₋out[143] = (/)((*)((*)(-1, ˍ₋arg1[11]), ˍ₋arg1[1]), (+)(ˍ₋arg1[11], ˍ₋arg2[14]))
                        ˍ₋out[144] = 0
                        ˍ₋out[145] = 0
                        ˍ₋out[146] = 0
                        ˍ₋out[147] = 0
                        ˍ₋out[148] = 0
                        ˍ₋out[149] = 0
                        ˍ₋out[150] = 0
                        ˍ₋out[151] = 0
                        ˍ₋out[152] = 0
                        ˍ₋out[153] = 0
                        ˍ₋out[154] = 0
                        ˍ₋out[155] = (/)((*)(-1, ˍ₋arg1[11]), (+)(ˍ₋arg1[11], ˍ₋arg2[14]))
                        ˍ₋out[156] = 0
                        ˍ₋out[157] = 0
                        ˍ₋out[158] = 0
                        ˍ₋out[159] = 0
                        ˍ₋out[160] = 0
                        ˍ₋out[161] = 0
                        ˍ₋out[162] = 0
                        ˍ₋out[163] = 0
                        ˍ₋out[164] = 0
                        ˍ₋out[165] = 0
                        ˍ₋out[166] = 0
                        ˍ₋out[167] = (/)((*)((*)(-1, ˍ₋arg1[11]), (+)((*)(-1, ˍ₋arg2[13]), (*)((*)(-1, ˍ₋arg2[12]), ˍ₋arg1[1]))), (^)((+)(ˍ₋arg1[11], ˍ₋arg2[14]), 2))
                        ˍ₋out[168] = 0
                        ˍ₋out[169] = 0
                        ˍ₋out[170] = 0
                        ˍ₋out[171] = 0
                        ˍ₋out[172] = 0
                        ˍ₋out[173] = 0
                        ˍ₋out[174] = 0
                        ˍ₋out[175] = ˍ₋arg1[8]
                        ˍ₋out[176] = (*)(-1, ˍ₋arg1[8])
                        ˍ₋out[177] = 0
                        ˍ₋out[178] = 0
                        ˍ₋out[179] = 0
                        ˍ₋out[180] = 0
                        ˍ₋out[181] = 0
                        ˍ₋out[182] = 0
                        ˍ₋out[183] = 0
                        ˍ₋out[184] = 0
                        ˍ₋out[185] = 0
                        ˍ₋out[186] = 0
                        ˍ₋out[187] = (*)(-1, ˍ₋arg1[7])
                        ˍ₋out[188] = ˍ₋arg1[7]
                        ˍ₋out[189] = 0
                        ˍ₋out[190] = 0
                        ˍ₋out[191] = 0
                        ˍ₋out[192] = 0
                        ˍ₋out[193] = 0
                        ˍ₋out[194] = 0
                        ˍ₋out[195] = 0
                        ˍ₋out[196] = 0
                        ˍ₋out[197] = 0
                        ˍ₋out[198] = (*)(-1, ˍ₋arg1[6])
                        ˍ₋out[199] = ˍ₋arg1[6]
                        ˍ₋out[200] = 0
                        ˍ₋out[201] = 0
                        ˍ₋out[202] = 0
                        ˍ₋out[203] = 0
                        ˍ₋out[204] = 0
                        ˍ₋out[205] = 0
                        ˍ₋out[206] = 0
                        ˍ₋out[207] = 0
                        ˍ₋out[208] = 0
                        ˍ₋out[209] = (*)(-1, ˍ₋arg1[5])
                        ˍ₋out[210] = 0
                        ˍ₋out[211] = ˍ₋arg1[5]
                        ˍ₋out[212] = 0
                        ˍ₋out[213] = 0
                        ˍ₋out[214] = 0
                        ˍ₋out[215] = 0
                        ˍ₋out[216] = 0
                        ˍ₋out[217] = 0
                        ˍ₋out[218] = 0
                        ˍ₋out[219] = 0
                        ˍ₋out[220] = 0
                        ˍ₋out[221] = 0
                        ˍ₋out[222] = 0
                        ˍ₋out[223] = (*)(-1, ˍ₋arg1[7])
                        ˍ₋out[224] = 0
                        ˍ₋out[225] = 0
                        ˍ₋out[226] = 0
                        ˍ₋out[227] = 0
                        ˍ₋out[228] = 0
                        ˍ₋out[229] = 0
                        ˍ₋out[230] = 0
                        ˍ₋out[231] = 0
                        ˍ₋out[232] = 0
                        ˍ₋out[233] = 0
                        ˍ₋out[234] = 0
                        ˍ₋out[235] = 0
                        ˍ₋out[236] = 0
                        ˍ₋out[237] = (+)(ˍ₋arg1[10], (*)(-1, ˍ₋arg1[9]))
                        ˍ₋out[238] = (+)((*)(-1, ˍ₋arg1[10]), (*)(-1, (/)((*)(-1, ˍ₋arg1[7]), ˍ₋arg2[2])))
                        ˍ₋out[239] = 0
                        ˍ₋out[240] = 0
                        ˍ₋out[241] = (+)((*)(-1, ˍ₋arg1[1]), (/)(ˍ₋arg1[7], ˍ₋arg2[2]))
                        ˍ₋out[242] = 0
                        ˍ₋out[243] = 0
                        ˍ₋out[244] = 0
                        ˍ₋out[245] = 0
                        ˍ₋out[246] = 0
                        ˍ₋out[247] = 0
                        ˍ₋out[248] = 0
                        ˍ₋out[249] = 0
                        ˍ₋out[250] = 0
                        ˍ₋out[251] = 0
                        ˍ₋out[252] = 0
                        ˍ₋out[253] = 0
                        ˍ₋out[254] = 0
                        ˍ₋out[255] = 0
                        ˍ₋out[256] = 0
                        ˍ₋out[257] = ˍ₋arg1[6]
                        ˍ₋out[258] = (*)(-1, ˍ₋arg1[6])
                        ˍ₋out[259] = 0
                        ˍ₋out[260] = 0
                        ˍ₋out[261] = 0
                        ˍ₋out[262] = 0
                        ˍ₋out[263] = 0
                        ˍ₋out[264] = 0
                        ˍ₋out[265] = 0
                        ˍ₋out[266] = (+)(ˍ₋arg1[3], (*)(-1, ˍ₋arg1[2]))
                        ˍ₋out[267] = (*)(-1, ˍ₋arg1[3])
                        ˍ₋out[268] = ˍ₋arg1[2]
                        ˍ₋out[269] = 0
                        ˍ₋out[270] = 0
                        ˍ₋out[271] = 0
                        ˍ₋out[272] = 0
                        ˍ₋out[273] = 0
                        ˍ₋out[274] = 0
                        ˍ₋out[275] = 0
                        ˍ₋out[276] = 0
                        ˍ₋out[277] = 0
                        ˍ₋out[278] = 0
                        ˍ₋out[279] = 0
                        ˍ₋out[280] = 0
                        ˍ₋out[281] = 0
                        ˍ₋out[282] = 1
                        ˍ₋out[283] = 0
                        ˍ₋out[284] = 0
                        ˍ₋out[285] = 0
                        ˍ₋out[286] = 0
                        ˍ₋out[287] = 0
                        ˍ₋out[288] = 0
                        ˍ₋out[289] = 0
                        ˍ₋out[290] = 0
                        ˍ₋out[291] = 1
                        ˍ₋out[292] = 0
                        ˍ₋out[293] = 0
                        ˍ₋out[294] = 0
                        ˍ₋out[295] = 0
                        ˍ₋out[296] = 0
                        ˍ₋out[297] = 0
                        ˍ₋out[298] = 0
                        ˍ₋out[299] = 0
                        ˍ₋out[300] = 0
                        #= ~/.julia/packages/SymbolicUtils/Hzfq3/src/code.jl:1217 =#
                        ˍ₋out
                    end
            end
        end
end

# --- observed / eliminated variables, keyed by symbol ---
const UVA_PADOVA_OBSERVED = (
    I_u = function (ˍ₋arg1, ˍ₋arg2, t)
    #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:170 =# @inbounds begin
            #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:170 =#
            begin
                (/)(ˍ₋arg1[7], ˍ₋arg2[2])
            end
        end
end,
    G_u = function (ˍ₋arg1, ˍ₋arg2, t)
    #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:170 =# @inbounds begin
            #= ~/.julia/packages/Symbolics/1QFRL/src/build_function.jl:170 =#
            begin
                (/)(ˍ₋arg1[12], ˍ₋arg2[1])
            end
        end
end,
)
