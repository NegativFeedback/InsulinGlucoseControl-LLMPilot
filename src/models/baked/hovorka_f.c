/* Emitted expressions use `ifelse`, which Symbolics' CTarget does not
   lower to a ternary. Defining it here keeps the emitted mathematics
   byte-identical to the Julia artifact rather than reformulating the
   conditionals, which would diverge the two without any test noticing. */
static inline double ifelse(int cond, double a, double b) { return cond ? a : b; }

#include <math.h>
void hovorka_f(double* du, const double* RHS1, const double* RHS2, const double RHS3) {
  du[0] = -1 * RHS2[9] * RHS1[0] + RHS1[7] * RHS2[10] * RHS2[9];
  du[1] = -1 * RHS2[8] * RHS1[1] + RHS1[7] * RHS2[7] * RHS2[8];
  du[2] = -1 * RHS2[5] * RHS1[2] + RHS1[7] * RHS2[6] * RHS2[5];
  du[3] = RHS1[4] / RHS2[11] + (-1 * RHS1[3]) / RHS2[11];
  du[4] = RHS2[16] + (-1 * RHS1[4]) / RHS2[11];
  du[5] = RHS1[6] * RHS1[2] + -1 * RHS1[5] * (RHS2[0] + RHS1[1]);
  du[6] = ifelse(RHS1[6] / (RHS2[1] * RHS2[4]) >= 9.0, -0.003 * RHS2[1] * RHS2[4] * (-9.0 + RHS1[6] / (RHS2[1] * RHS2[4])), 0.0) + RHS1[8] / RHS2[14] + RHS1[6] * (-1 * RHS1[2] + (-1 * RHS2[1] * ifelse(RHS1[6] / (RHS2[1] * RHS2[4]) >= 4.5, RHS2[3], (0.2222222222222222 * RHS2[3] * RHS1[6]) / (RHS2[1] * RHS2[4]))) / RHS1[6]) + RHS1[5] * RHS2[0] + RHS2[1] * RHS2[2] * (1 + -1 * RHS1[0]);
  du[7] = RHS1[3] / (RHS2[1] * RHS2[12] * RHS2[11]) + -1 * RHS1[7] * RHS2[13];
  du[8] = RHS1[9] / RHS2[14] + (-1 * RHS1[8]) / RHS2[14];
  du[9] = (-1 * RHS1[9]) / RHS2[14] + RHS2[15] * RHS2[17];
}
