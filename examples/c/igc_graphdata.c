/* Can a C caller obtain everything needed to reconstruct detailed graphs?
 * Enumerates every series, pulls each one, enumerates metrics, reads the
 * covariance and the report. No plotting in the library by design, so this
 * is the whole contract. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "igc.h"

static void die(const char *what, int rc) {
    char msg[1024] = {0};
    igc_last_error_message(msg, (int)sizeof msg);
    fprintf(stderr, "%s failed rc=%d: %s\n", what, rc, msg);
    exit(1);
}

int main(void) {
    int rc, model = 0, trace = 0;
    const char *pn = "BW"; double pv[] = {70.0};
    if ((rc = igc_model_create("hovorka", pn, pv, 1, &model)) != IGC_OK) die("model_create", rc);

    /* Every component is an explicit handle -- the registry refuses an
     * unknown one rather than falling back to a default silently. */
    int sensor = 0, actuator = 0, controller = 0, estimator = 0;
    if ((rc = igc_create("sensor",   "cgm",         "", NULL, 0, model, 0,      &sensor))    != IGC_OK) die("create sensor", rc);
    if ((rc = igc_create("actuator", "pump",        "", NULL, 0, model, 0,      &actuator))  != IGC_OK) die("create actuator", rc);
    /* basal_rate is required -- the registry refuses a controller whose
     * parameters are unspecified rather than inventing a default dose. */
    /* FOUR required parameters. The registry refuses a controller whose
     * parameters are unspecified rather than inventing a dose -- correct
     * behaviour for something that decides insulin. */
    const char *cpn = "basal_rate,carb_ratio,correction_factor,target_glucose";
    double cpv[] = {5.848, 10.0, 2.0, 6.0};
    if ((rc = igc_create("controller","basal_bolus", cpn, cpv, 4, model, sensor, &controller)) != IGC_OK) die("create controller", rc);
    if ((rc = igc_create("estimator","ekf",         "", NULL, 0, model, sensor, &estimator)) != IGC_OK) die("create estimator", rc);

    int nx = 0;
    if ((rc = igc_state_count(model, &nx)) != IGC_OK) die("state_count", rc);
    double x0[32] = {0};
    for (int i = 1; i <= nx; ++i) {
        char nm[64] = {0};
        igc_state_name(model, i, nm, (int)sizeof nm);
        if      (!strcmp(nm, "Q1"))  x0[i-1] = 100.0;
        else if (!strcmp(nm, "Q2"))  x0[i-1] = 100.0;
        else if (!strcmp(nm, "I_t")) x0[i-1] = 5.0;
    }
    double carbs[] = {50.0}, mtimes[] = {180.0};
    if ((rc = igc_simulate(model, controller, estimator, sensor, actuator,
                           x0, nx, carbs, mtimes, 1,
                           0.0, 720.0, 5.0, 1, 0.1, &trace)) != IGC_OK) die("simulate", rc);

    int len = 0, nser = 0, nmet = 0;
    if ((rc = igc_trace_length(trace, &len)) != IGC_OK) die("trace_length", rc);
    if ((rc = igc_trace_series_count(trace, &nser)) != IGC_OK) die("series_count", rc);
    printf("trace: %d samples, %d series\n", len, nser);

    /* every series, by name, into caller-owned memory */
    double *buf = malloc((size_t)len * sizeof(double));
    int shown = 0, pulled = 0;
    for (int i = 1; i <= nser; ++i) {
        char nm[128] = {0};
        if (igc_trace_series_name(trace, i, nm, (int)sizeof nm) < 0) die("series_name", -1);
        if ((rc = igc_trace_series(trace, nm, buf, len)) != IGC_OK) {
            printf("  %-16s FAILED rc=%d\n", nm, rc); continue;
        }
        ++pulled;
        if (shown < 8) { printf("  %-16s [0]=%10.4f  [%d]=%10.4f\n", nm, buf[0], len-1, buf[len-1]); ++shown; }
    }
    printf("pulled %d/%d series\n", pulled, nser);

    if ((rc = igc_trace_metric_count(trace, &nmet)) != IGC_OK) die("metric_count", rc);
    printf("metrics: %d  e.g.", nmet);
    for (int i = 1; i <= (nmet < 4 ? nmet : 4); ++i) {
        char nm[128] = {0}; double v = 0.0;
        igc_trace_metric_name(trace, i, nm, (int)sizeof nm);
        igc_trace_metric(trace, nm, 0.0/0.0, &v);
        printf(" %s=%.4g", nm, v);
    }
    printf("\n");

    char *rep = malloc(65536);
    rc = igc_trace_report(trace, rep, 65536);
    printf("report: %s (%d bytes)\n", rc > 0 ? "OK" : "unavailable", rc);
    free(buf); free(rep);
    return 0;
}
