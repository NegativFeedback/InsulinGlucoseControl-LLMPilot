/* Emitted expressions use `ifelse`, which Symbolics' CTarget does not
   lower to a ternary. Defining it here keeps the emitted mathematics
   byte-identical to the Julia artifact rather than reformulating the
   conditionals, which would diverge the two without any test noticing. */
static inline double ifelse(int cond, double a, double b) { return cond ? a : b; }

#include <math.h>
void uva_padova_f(double* du, const double* RHS1, const double* RHS2, const double RHS3) {
  du[0] = (RHS1[6] * RHS2[20]) / RHS2[1] + -1 * RHS1[0] * RHS2[20];
  du[1] = RHS1[2] * RHS2[22] + -1 * RHS1[1] * RHS2[22];
  du[2] = RHS2[24] + -1 * RHS1[2] * RHS2[22];
  du[3] = -1 * RHS1[3] * RHS2[4] + RHS1[1] * RHS2[22];
  du[4] = RHS1[5] * RHS2[21] + -1 * RHS1[4] * RHS2[17];
  du[5] = RHS2[23] + RHS1[5] * (-1 * RHS2[16] + -1 * RHS2[21]);
  du[6] = RHS1[7] * RHS2[14] + RHS1[6] * (-1 * RHS2[15] + -1 * RHS2[18]) + RHS1[5] * RHS2[16] + RHS1[4] * RHS2[17];
  du[7] = -1 * RHS1[7] * RHS2[14] + RHS1[6] * RHS2[15];
  du[8] = -1 * (-1 * RHS1[9] + RHS1[8]) * RHS2[19];
  du[9] = -1 * (RHS1[9] + (-1 * RHS1[6]) / RHS2[1]) * RHS2[19];
  du[10] = (RHS1[10] * (-1 * RHS2[12] + -1 * RHS2[11] * RHS1[0])) / (RHS1[10] + RHS2[13]) + RHS1[11] * RHS2[10] + -1 * RHS1[10] * RHS2[2];
  du[11] = -1 * RHS2[3] + ifelse(0.0 < RHS2[9] + -1 * RHS1[11] * RHS2[8] + -1 * RHS1[8] * RHS2[7], RHS2[9] + -1 * RHS1[11] * RHS2[8] + -1 * RHS1[8] * RHS2[7], 0.0) + (RHS1[3] * RHS2[5] * RHS2[4]) / RHS2[6] + -1 * RHS1[11] * RHS2[10] + RHS1[10] * RHS2[2];
}
