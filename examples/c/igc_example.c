/* examples/c/igc_example.c — minimal C caller.
 *
 * Build the library first:  julia --project=build build/build_library.jl
 * Then:
 *   cc -I../../lib/include -L../../lib/lib -linsulinglucosecontrol \
 *      -o igc_example igc_example.c
 *   LD_LIBRARY_PATH=../../lib/lib ./igc_example
 *
 * Demonstrates the one thing a C caller must get right: BUILD THE STATE
 * VECTOR BY NAME. The storage order is not the published equation order.
 */
#include <stdio.h>
#include <string.h>
#include "igc.h"

static void die(const char *what, int rc) {
    char msg[512];
    igc_last_error_message(msg, (int)sizeof msg);
    fprintf(stderr, "%s failed (rc=%d): %s\n", what, rc, msg);
}

int main(void) {
    char ver[64];
    if (igc_version(ver, (int)sizeof ver) < 0) return 1;
    printf("IGC ABI version %s\n", ver);

    int handle = 0;
    const char *pnames = "BW";
    double pvals[] = {70.0};
    int rc = igc_model_create("hovorka", pnames, pvals, 1, &handle);
    if (rc != IGC_OK) { die("igc_model_create", rc); return 1; }

    int nx = 0;
    if ((rc = igc_state_count(handle, &nx)) != IGC_OK) { die("igc_state_count", rc); return 1; }
    printf("states: %d\n", nx);

    /* Build x by NAME. Anything not named here starts at zero. */
    double x[32] = {0};
    for (int i = 1; i <= nx; ++i) {
        char nm[32];
        int n = igc_state_name(handle, i, nm, (int)sizeof nm);
        if (n < 0) { die("igc_state_name", n); return 1; }
        if      (!strcmp(nm, "Q1"))  x[i-1] = 100.0;
        else if (!strcmp(nm, "Q2"))  x[i-1] = 100.0;
        else if (!strcmp(nm, "I_t")) x[i-1] = 5.0;
        printf("  [%d] %-5s = %g\n", i, nm, x[i-1]);
    }

    double g = 0.0;
    if ((rc = igc_observable(handle, "G_t", x, nx, &g)) != IGC_OK) {
        die("igc_observable", rc); return 1;
    }
    printf("initial glucose: %.4f mmol/L\n", g);

    /* Six hours of open-loop basal at 10 mU/min, 5-minute steps. */
    double u[] = {10.0}, d[] = {0.0}, xn[32];
    for (int k = 0; k < 72; ++k) {
        rc = igc_advance_n(handle, x, nx, u, 1, d, 1, k * 5.0, 5.0, xn);
        if (rc != IGC_OK) { die("igc_advance_n", rc); return 1; }
        memcpy(x, xn, (size_t)nx * sizeof(double));
    }
    igc_observable(handle, "G_t", x, nx, &g);
    printf("glucose after 6 h: %.4f mmol/L\n", g);

    igc_model_release(handle);
    return 0;
}
