#include <math.h>
void bergman_f(double* du, const double* RHS1, const double* RHS2, const double RHS3) {
  du[0] = (RHS1[1] + -1 * RHS2[5]) * RHS2[4] + -1 * RHS1[0] * RHS2[3];
  du[1] = RHS2[8] / RHS2[7] + -1 * (RHS1[1] + -1 * RHS2[5]) * RHS2[6];
  du[2] = RHS2[9] / RHS2[2] + RHS1[2] * (-1 * RHS1[0] + -1 * RHS2[0]) + RHS2[1] * RHS2[0];
}
