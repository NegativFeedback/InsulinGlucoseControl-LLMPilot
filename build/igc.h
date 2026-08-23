/* igc.h — C interface to InsulinGlucoseControl.
 *
 * Generated against ABI version 1.1.0 (see IGC_ABI_VERSION in
 * src/api/c_abi.jl). Call igc_version() first and check it.
 *
 * CONVENTIONS
 *   - Every function returns int: 0 (IGC_OK) or a negative error code,
 *     EXCEPT the string-returning ones, which return the number of bytes
 *     written (a positive count) or a negative error code.
 *   - All buffers are caller-allocated and caller-sized. Nothing here
 *     allocates memory the caller is expected to free.
 *   - On any error, igc_last_error_message() returns a human-readable
 *     description for the CALLING THREAD.
 *
 * STATE ORDERING — READ THIS
 *   The state vector order is chosen by the symbolic simplifier and is NOT
 *   the order the model equations are published in. For Hovorka it is
 *   currently [x3 x2 x1 s2 s1 Q2 Q1 I_t G2 G1] — glucose mass Q1 is at
 *   index 7, not 1. Never hardcode an index. Call igc_state_name() for
 *   each index and build your vector by name.
 */
#ifndef IGC_H
#define IGC_H
#ifdef __cplusplus
extern "C" {
#endif

#define IGC_OK                    0
#define IGC_ERR_INVALID_ARGUMENT (-1)
#define IGC_ERR_INVALID_HANDLE   (-2)
#define IGC_ERR_BUFFER_TOO_SMALL (-3)
#define IGC_ERR_INTERNAL         (-4)

/* ABI version string, e.g. "1.0.0". Returns bytes written. */
int igc_version(char *buf, int buflen);

/* Last error for the calling thread. Returns bytes written. */
int igc_last_error_message(char *buf, int buflen);

/* Construct a model. name is "hovorka" | "bergman" | "uva_padova".
 * param_names is a comma-separated list ("BW,S_IT"); param_values has
 * nparams entries in the same order. Pass nparams=0 and NULLs for
 * defaults. Writes the handle to *out_handle. */
int igc_model_create(const char *name, const char *param_names,
                     const double *param_values, int nparams,
                     int *out_handle);

/* Release a handle. Releasing an unknown handle is INVALID_HANDLE. */
int igc_model_release(int handle);

/* Number of states. */
int igc_state_count(int handle, int *out);

/* Name of state `index` (1-based). Returns bytes written. */
int igc_state_name(int handle, int index, char *buf, int buflen);

/* Number of control channels. igc_advance()'s scalar u is valid only
 * when this is 1. */
int igc_control_input_count(int handle, int *out);

/* Single-channel convenience. Refuses on multi-channel models. */
int igc_advance(int handle, const double *x, int nx,
                double u, double d, double t, double dt, double *out);

/* Channel-generic advance. u has nu entries ordered per the model's
 * control inputs; d has nd entries per its disturbance inputs. */
int igc_advance_n(int handle, const double *x, int nx,
                  const double *u, int nu, const double *d, int nd,
                  double t, double dt, double *out);

/* Read an observable by NUL-terminated name, e.g. "G_t". */
int igc_observable(int handle, const char *name, const double *x, int nx,
                   double *out);

/* Continuous-time Jacobian, COLUMN-MAJOR, nx*nx doubles. */
int igc_linearize(int handle, const double *x, int nx,
                  double u, double d, double t, double *out);

/* ── registry introspection ─────────────────────────────────────────
 *
 * The API is SELF-DESCRIBING. Enumerate kinds, then names within a kind,
 * then parameters of a name — no hardcoded lists, no header constants to
 * fall out of date. This is what lets new controllers and estimators
 * appear without any ABI change.
 */
int igc_kind_count(int *out);
int igc_kind_name(int index, char *buf, int buflen);          /* 1-based */
int igc_entry_count(const char *kind, int *out);
int igc_entry_name(const char *kind, int index, char *buf, int buflen);
int igc_param_count(const char *kind, const char *name, int *out);
/* Writes "<name>|<kind>|<required>|<default>|<doc>" */
int igc_param_info(const char *kind, const char *name, int index,
                   char *buf, int buflen);

/* ── generic construction ───────────────────────────────────────────
 *
 * Builds any registered type. Pass 0 for a handle the entry does not need.
 *
 * DISCOVER the valid `kind` values at runtime with igc_kind_count and
 * igc_kind_name rather than hardcoding them — the set grows without an ABI
 * change, which is the whole point of the registry. The list below is a
 * convenience snapshot, kept honest by a test that parses this very line
 * and compares it against the live registry (test_api_conformance.jl):
 *
 *   IGC_KINDS: actuator controller estimator model sensor stage_cost terminal_cost
 *
 * SYMBOL-VALUED parameters cannot arrive as doubles; encode them inside
 * param_names as "name=value", e.g. "horizon,dt,solver=fminbox", and pass
 * a placeholder double for that slot.
 *
 * CONTEXT HANDLES beyond model_handle and sensor_handle — an objective, and
 * in future an inner controller or a linearized model — are encoded the
 * same way: name the slot "ctx:<field>" and pass the HANDLE as its double.
 * Those two arguments exist only because they came first; new non-scalar
 * dependencies must not grow this signature.
 *
 *   int sc, ctrl;
 *   igc_create("stage_cost", "risk_space", "u_weight",
 *              (double[]){0.02}, 1, 0, 0, &sc);
 *   double pv[4] = {4, 5, 6, (double)sc};
 *   igc_create("controller", "nmpc",
 *              "horizon,dt,target_glucose,ctx:stage_cost",
 *              pv, 4, model, 0, &ctrl);
 *
 * An unknown or released context handle is an error, never a silent
 * fallback to the constructor's default.
 */
int igc_create(const char *kind, const char *name,
               const char *param_names, const double *param_values,
               int nparams, int model_handle, int sensor_handle,
               int *out_handle);

/* ── closed-loop simulation ─────────────────────────────────────────
 *
 * Returns a TRACE HANDLE; read series out with igc_trace_series. The
 * controller's and estimator's internal states are constructed
 * internally, so no warm start or covariance is marshalled.
 * seed = 0 means non-deterministic.
 */
int igc_simulate(int model, int controller, int estimator,
                 int sensor, int actuator,
                 const double *x0, int nx,
                 const double *meal_carbs, const double *meal_times, int nmeals,
                 double t0, double tf, double dt,
                 int seed, double p0_scale, int *out_trace);

int igc_trace_length(int trace, int *out);
int igc_trace_series_count(int trace, int *out);
int igc_trace_series_name(int trace, int index, char *buf, int buflen);
/* Series names, all discoverable via igc_trace_series_count/_name:
 *
 *   "t"              time
 *   "<observable>"   what the SENSOR recorded, e.g. "G_t"
 *   "u:<channel>"    input DELIVERED
 *   "uc:<channel>"   input COMMANDED   (uc - u is the actuator error)
 *   "ur:<channel>"   input REPORTED    (pump telemetry)
 *   "x:<state>"      ground truth
 *   "xh:<state>"     ESTIMATE
 *   "P:<state>"      per-state variance, for uncertainty bands
 *
 * Everything needed to reconstruct estimate-vs-truth, actuator
 * discrepancy and error bands on the caller's side. n must equal
 * igc_trace_length. Never index states positionally -- the storage order
 * is not the published equation order. */
int igc_trace_series(int trace, const char *name, double *out, int n);
/* target = NaN uses the model default band. */
int igc_trace_metric(int trace, const char *name, double target, double *out);
/* Enumerate the metrics. igc_trace_metric reads one by NAME, which is only
 * usable if the caller knows the names; without these it must hard-code a
 * list and silently miss anything added later. */
int igc_trace_metric_count(int trace, int *out);
int igc_trace_metric_name(int trace, int index, char *buf, int buflen);
/* Estimator covariance at tick k (1-based), ROW-MAJOR, n*n doubles.
 * "P:<state>" gives the diagonal, which is what a band is drawn from; this
 * is for correlations and for NEES, which needs the full inverse.
 * Row-major because that is what C expects -- Julia's native column-major
 * would silently transpose. */
int igc_trace_covariance(int trace, int k, double *out, int n);
/* The full markdown report as a NUL-terminated string. Visualization is not
 * in the compiled library, so read-back is load-bearing: a caller must be
 * able to obtain the narrative as well as the numbers. Returns bytes
 * written, or IGC_ERR_BUFFER_TOO_SMALL. */
int igc_trace_report(int trace, char *buf, int buflen);

/* Traces are released with igc_model_release — the handle registry is
 * shared across object kinds. */

#ifdef __cplusplus
}
#endif
#endif /* IGC_H */
