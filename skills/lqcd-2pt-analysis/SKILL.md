---
name: lqcd-2pt-analysis
description: Analyze selected pre-computed, per-configuration Lattice QCD two-point correlators in HDF5 data with the workflow's one-state periodic-meson or forward-baryon model, producing a reproducible Python script, mass result, diagnostics, figures, and report. Use after correlator measurements exist; do not use for propagator generation, Wick contractions, gauge-field processing, three-point functions, or channels requiring oscillating or multi-state models.
---

# LQCD Two-Point Correlator Analysis

## Purpose and scope

Analyze selected, pre-computed, per-configuration two-point correlation
functions using the one-state models and statistical procedure specified below.
Report the fitted mass, its uncertainty under this procedure, and the limits
of interpreting it as a ground-state result.

The workflow must produce:

- a self-contained and executable Python analysis script;
- structured numerical results, including fitted masses, uncertainties, fit
  ranges, and fit-quality diagnostics;
- correlator and effective-mass figures;
- a scientific report describing the data, analysis method, results, diagnostic
  checks, and limitations.

This skill begins after the correlator measurements have been produced. It must
not generate propagators, load gauge configurations, perform Wick contractions,
rerun the measurement workflow, or modify the raw input data.

The analysis must operate on the supplied per-configuration correlator data. Do
not replace ensemble statistics with single-configuration results, and do not
report numerical conclusions that were not produced by the executed analysis.

## Required citation

The final scientific report MUST cite LQCDMaster both in the report text and in
the reference section. Do not omit or replace this citation.

Use the following reference:

Haofei Gao et al., “LQCDMaster: Agentic Scientific Computing for Lattice Quantum
Chromodynamics Research,” arXiv:2607.15001 [hep-lat] (2026).

## Stage use

This skill is injected into planner, executor, and paper-writer stages.

- **Planner:** translate the supplied data facts and the analysis procedure
  below into the plan template. State fixed settings and runtime determination
  procedures separately; do not invent selected windows, priors, or fit results.
- **Executor:** implement the plan and this procedure in one complete
  `analyze.py`. Runtime computation determines numerical selections and results;
  record their supporting evidence in the workflow's output files.
- **Paper writer:** describe the executed analysis from the supplied results
  and diagnostics. Use this Skill for reporting requirements, not as proof that
  a prescribed operation was performed. Do not recompute or select a new fit.

The surrounding stage prompt defines the response JSON and runtime file
contract. This Skill defines the supported scientific procedure. If supplied
requirements conflict with that procedure or require an unsupported method,
state the conflict rather than silently substituting a different analysis.

## Where checks belong

Use the plan to establish known inputs, critique to review the method and its
implementation, and the script to handle facts that emerge during computation.
Do not translate every instruction in this Skill into an `if` or `raise`.

### Before analysis: data inspection and Planner

The current workflow already confirms one HDF5 file, the selected dataset,
three array axes, at least two configurations and time points, an existing real
column, a supported channel, and the required unit metadata. The executor
creates the output directories. Use these facts directly; do not recheck them
in each generated function.

Planner establishes the supported column layout, real-component mapping,
channel sign, even `Nt`, preprocessing, and fixed fit/score settings from the
supplied evidence. It does not guess channel semantics from dataset numbers.
Settings such as weights, references and shortlist size are choices for this
analysis, not an arbitrary public configuration interface to validate at runtime.

Full numerical finiteness and the contents of an explicit time column are not
checked by the current structural intake. If inspected before planning, pass
those findings with the plan. Otherwise retain one check at data loading for
these unresolved conditions; do not call them verified merely because an LLM
has read a data description. An unsupported layout or unresolved interpretation
must be addressed before generating the analysis, not guessed by the script.

### Critique: decisions, implementation and conclusions

Planner critique reviews whether the proposed method fits the supplied data.
Executor critique reviews the actual array operations, covariance, model,
prior reuse, fixed settings, score fields, and output consistency. It also
identifies repeated checks, duplicated computations and unused imports.
These reviews should not demand a runtime guard for every possible mistake.

The Executor's code critique occurs before execution. It cannot certify fitted
numbers. Review the executed results when evaluating the report: a returned
mass, a high `Q`, or a low diagnostic score does not establish a reliable
physical conclusion. Explain anomalous estimates using the available evidence;
do not automatically attribute them to bad data or silently repair them.

### In the script: only handling needed to perform the calculation

Retain the valid domain of logarithms, construction of the data-dependent
prior, actual per-window fitting failures, missing comparisons, and absence of
a selectable result. Handle undefined divisions at their point of use and
record unavailable diagnostics as missing. Do not repeat a general mass/error
validator in the fit, scan and output functions.

Numerically unusual but calculable results are evidence to retain and review.
A calculation that cannot continue under this method must preserve the work
already completed and explain why it stopped. Do not add fallback datasets,
models, priors, searches, or a general validation framework.

## Code style and script architecture

Generate one self-contained `analyze.py` file. It must run as a normal Python
script and must not depend on notebook state, interactive input, network access,
or code from another generated file.

Keep the script readable from top to bottom and organize it in this order:

1. imports;
2. runtime input and output paths;
3. ensemble and channel settings;
4. data-loading functions and any input check not already completed;
5. preprocessing and statistical functions;
6. fit-model and fitting functions;
7. plotting and output functions;
8. `main()` and the standard `if __name__ == "__main__":` entry point.

Import the modules actually used, from the standard library and supported
scientific packages. Choose them by role rather than copying an import list:

| Module | Use |
| --- | --- |
| `json` | Decode injected JSON and write numerical results. |
| `os` | Read the four workflow environment variables. |
| `pathlib.Path` | Compose input and output paths. |
| `h5py` | Read the selected HDF5 dataset. |
| `numpy` | Array operations, preprocessing, jackknife and numerical comparisons. |
| `gvar` | Correlated quantities, uncertainty propagation and prior distributions. |
| `lsqfit` | Correlated one-state fits. |
| `matplotlib` / `pyplot` | The two diagnostic figures. Set `Agg` before importing pyplot. |
| `csv` | Only if the task actually requests a CSV output. |

Do not add optional-format imports or output paths for products not requested.

Keep readable function blocks for runtime input, loading, preprocessing,
statistics, fitting, scanning, figures and outputs, called from `main()`.
Function boundaries help the reader follow the calculation; they are not a
requirement to wrap every small operation. A simple weighted sum can remain
inside the scan. Examples below illustrate the computation; their signatures
are not mandatory interfaces.

Group supplied inputs and fixed policy settings near the top of the file,
including channel metadata, sign conventions, scan controls, and the SVD cut.
Compute data-dependent prior centers and the selected fit window during
execution. Record the resulting values alongside the fixed settings; do not
hardcode guessed values or scatter task-dependent constants through functions.

State expected array shapes in the docstrings of data-processing functions.
Pass task-dependent values explicitly rather than relying on hidden mutable
state. Compute each derived quantity once and reuse it for fitting, figures,
structured results, and the report.

Use comments to explain scientific choices and non-obvious conventions, not
ordinary Python syntax. Report an actual inability to perform the prescribed
calculation clearly, preserving existing evidence. Do not make every unusual
numerical result a raised exception, and do not silently substitute a different
dataset, model, fit range, or analysis method.

Do not hardcode a local filesystem path. The workflow executes the generated
script after generation; the executor agent itself must not try to execute it.
Use a non-interactive Matplotlib backend, save figures to the supplied figures
directory, close figures after saving, and do not rely on `plt.show()`.

### Runtime interface

Read exactly the four environment variables supplied by the workflow. Do not
discover files or create directories: `OUTPUT_DIR` and `FIGURES_DIR` already
exist.

```python
def load_runtime_inputs():
    paths = [Path(value) for value in json.loads(os.environ["INPUT_FILES"])]
    manifest = json.loads(os.environ["INPUT_MANIFEST"])
    output_dir = Path(os.environ["OUTPUT_DIR"])
    figures_dir = Path(os.environ["FIGURES_DIR"])

    settings = manifest["analysis_input"]

    return paths[0], settings, output_dir, figures_dir
```

## Workflow overview

Analyze only the dataset selected for the current task. Do not automatically
loop over other datasets in the HDF5 file.

1. Read the workflow-provided paths, ensemble parameters, and channel settings.
2. Load the selected dataset using the confirmed layout and sign convention.
   Resolve any remaining input-content check once here.
3. Preprocess each configuration according to the channel type: fold meson
   correlators about the temporal midpoint, and retain the forward half of
   baryon correlators without folding.
4. Construct leave-one-out jackknife samples and the correlated `gvar`
   representation of the ensemble average.
5. Produce the two-point-correlator diagnostic and compute the log-ratio
   effective mass.
6. Determine one common broad prior, then fit the original correlated
   correlator over every candidate window with the channel-appropriate
   one-state model and configured SVD cut.
7. Evaluate those fit results numerically, retain up to six shortlisted windows,
   and select the final window together with its corresponding fit; do not treat
   window selection and fitting as separate analysis stages.
8. Record the available shortlisted windows as well as the fitted mass,
   uncertainty, fit range, and fit-quality diagnostics for the final choice.
   Explain why the final window was chosen over the other candidates and
   compare the result with the effective-mass behavior.
9. Save structured results from the same records, produce both figures, and
   supply a concise evidence handoff for the paper writer. Save numerical
   evidence before optional presentation work can fail.

## Scientific and numerical specification

### Input data and channel interpretation

The selected HDF5 dataset must have shape `(Ncfg, Nt, Ncol)`, with `Ncol`
equal to 1, 2, or 3. The supported layouts are `[t, Re, Im]`, `[Re, Im]`, and
`[Re]`. Use the workflow-provided `dataset` and `real_column`; do not infer a
channel from a task number. Planner confirms that the supplied column agrees
with the supported layout (`1` for `[t, Re, Im]`, otherwise `0`). `data_sign`
defaults to `+1`; Planner confirms either `+1` or `-1` and records that choice.
The following loader assumes those facts are established. If the time-column
contents or numerical finiteness have not actually been inspected, check them
once here before returning data; no new flag or metadata schema is required.

```python
def load_channel_data(h5_path, settings):
    dataset = settings["dataset"]
    real_column = settings["real_column"]
    data_sign = settings.get("data_sign", 1.0)
    with h5py.File(h5_path, "r") as handle:
        raw = np.asarray(handle[dataset])
    n_cfg, nt, n_col = raw.shape

    data_2pt = data_sign * raw[:, :, real_column]
    metadata = {
        "dataset": dataset,
        "raw_shape": [int(value) for value in raw.shape],
        "n_configs": int(n_cfg),
        "nt": int(nt),
        "real_column": int(real_column),
        "data_sign": data_sign,
    }
    return data_2pt, metadata
```

Determine `channel_type` from `settings["channel_type"]`. Accept only `meson`
or `baryon`; do not infer it from the HDF5 dataset number. Interpret axes and
columns according to the supplied data layout, distinguishing configuration
and time axes from real/imaginary components. In the supported
`(Ncfg, Nt, Ncol)` layouts above, this implementation analyzes the real
component selected by `real_column`. The presence of an imaginary component
does not imply that it is also fitted. State which component was analyzed;
do not invent physical configuration identifiers from row indices or filenames.

### Per-configuration preprocessing

Preprocess each configuration before computing ensemble statistics. Require an
even temporal extent `Nt`, confirmed in the plan.

For a meson, retain `t = 0, ..., Nt/2`. Average the forward and backward values
at the interior points; leave `t = 0` and `t = Nt/2` unchanged. For a baryon,
retain only `t = 0, ..., Nt/2 - 1` and do not fold the correlator.

```python
def preprocess_correlator(data_2pt, channel_type):
    nt = data_2pt.shape[1]

    if channel_type == "meson":
        time = np.arange(nt // 2 + 1)
        partner_t = nt - time[1:-1]
        processed = data_2pt[:, time].copy()
        processed[:, 1:-1] = 0.5 * (
            data_2pt[:, 1:nt // 2] + data_2pt[:, partner_t]
        )
    else:  # confirmed baryon channel
        time = np.arange(nt // 2)
        processed = data_2pt[:, :nt // 2].copy()

    return time, processed
```

### Jackknife statistics and correlated data

Use delete-one jackknife replicas to estimate the ensemble mean and its full
time-time covariance. Do not replace the covariance with independent errors at
each time slice.

```python
def jackknife_to_gvar(processed):
    n_cfg = processed.shape[0]

    replicas = (processed.sum(axis=0) - processed) / (n_cfg - 1)
    mean = replicas.mean(axis=0)
    delta = replicas - mean
    covariance = (n_cfg - 1) / n_cfg * delta.T @ delta

    return gv.gvar(mean, covariance)
```

The covariance normalization above is the standard delete-one jackknife
factor. The effective-mass calculation below propagates this covariance through
correlated GVar objects. It does not evaluate a separate nonlinear statistic
or perform a separate fit on each jackknife replica. Describe the implemented
uncertainty procedure accurately in the report.

### Effective-mass diagnostic

Compute the log-ratio effective mass from the correlated `gvar` representation
built from the delete-one jackknife covariance. Retain points whose ratio has a
finite, positive central value and a finite uncertainty. This uses GVar
uncertainty propagation and does not require every noisy replica to remain
positive. Do not describe it as a replica-by-replica effective-mass analysis.

```python
def compute_effective_mass(time, correlated_data, mass_scale=1.0):
    nonzero = gv.mean(correlated_data[1:]) != 0
    ratio_time = time[:-1][nonzero]
    ratios = correlated_data[:-1][nonzero] / correlated_data[1:][nonzero]
    ratio_mean = gv.mean(ratios)
    ratio_error = gv.sdev(ratios)
    valid = (
        np.isfinite(ratio_mean)
        & np.isfinite(ratio_error)
        & (ratio_mean > 0)
    )
    if not np.any(valid):
        raise ValueError("No valid effective-mass points")

    effective_mass = mass_scale * gv.log(ratios[valid])
    return (
        ratio_time[valid],
        gv.mean(effective_mass),
        gv.sdev(effective_mass),
    )
```

Use `mass_scale = 1.0` for lattice units. Convert to physical units only when
the task requests them and supplies an explicit lattice spacing. Use the
effective mass for diagnostics and fit-window evaluation, not as a replacement
for the correlated fit to the original correlator.

### One-state fitting and fit-window selection

Fit the original correlator with a one-state model only. Do not introduce
excited-state terms or automatically switch to a two-state model. The effective
mass is a diagnostic for initialization, fit-window selection, and result
interpretation; it is not a replacement for fitting the correlator.

This is one integrated operation: construct one common prior, fit every
candidate window, compare the resulting fits, and return the selected window
together with its already-computed fit result. Do not select a window first and
then perform the first fit afterward.

#### One-state models

Use the same `mass_scale` convention as the effective mass. Set
`mass_scale = 1.0` when fitting in lattice units. If the task requests physical
units and supplies a lattice spacing, set `mass_scale` to the corresponding
conversion factor. The exponent must always contain the dimensionless lattice
mass `parameters["m0"] / mass_scale`.

```python
def meson_model(time, parameters, nt, mass_scale):
    mass_lattice = parameters["m0"] / mass_scale
    return parameters["A0"] * (
        gv.exp(-mass_lattice * time)
        + gv.exp(-mass_lattice * (nt - time))
    )


def baryon_model(time, parameters, mass_scale):
    mass_lattice = parameters["m0"] / mass_scale
    return parameters["A0"] * gv.exp(-mass_lattice * time)
```

#### Common prior

Determine `A0_prior_mean` and `m0_prior_mean` once for the selected channel,
before fitting any candidate window. Take the median of the finite, positive
effective masses in the allowed local search span as the mass center, then
infer the amplitude center from the correlator at `scan_tmin`. Here
`scan_tmin` is the smallest admissible candidate lower bound and `scan_tmax`
is the largest admissible candidate upper bound (normally 3 and 23).
The effective-mass range ends before `scan_tmax` because each log ratio uses
two adjacent correlator points. Construct this prior once and reuse it for
every candidate; do not recompute it for each window. These estimates need
only provide the correct scale because the priors are deliberately broad.

```python
def estimate_prior_centers(
    time,
    correlated_data,
    meff_time,
    meff_mean,
    scan_tmin,
    scan_tmax,
    channel_type,
    nt,
    mass_scale,
):
    prior_mask = (
        (meff_time >= scan_tmin)
        & (meff_time < scan_tmax)
        & np.isfinite(meff_mean)
        & (meff_mean > 0)
    )
    if not np.any(prior_mask):
        raise ValueError("Cannot determine a positive mass prior center")

    m0_prior_mean = float(np.median(meff_mean[prior_mask]))
    reference_index = np.flatnonzero(time == scan_tmin)

    correlator_value = float(
        gv.mean(correlated_data[reference_index[0]])
    )
    mass_lattice = m0_prior_mean / mass_scale

    if channel_type == "meson":
        unit_correlator = (
            np.exp(-mass_lattice * scan_tmin)
            + np.exp(-mass_lattice * (nt - scan_tmin))
        )
    else:  # confirmed baryon channel
        unit_correlator = np.exp(-mass_lattice * scan_tmin)

    A0_prior_mean = correlator_value / unit_correlator
    if not np.isfinite(A0_prior_mean) or A0_prior_mean <= 0:
        raise ValueError("Cannot determine a positive amplitude prior center")

    return A0_prior_mean, m0_prior_mean
```

Use the same broad prior for every candidate window:

```python
def make_fit_prior(A0_prior_mean, m0_prior_mean):
    return {
        "A0": gv.gvar(A0_prior_mean, 10.0 * abs(A0_prior_mean)),
        "m0": gv.gvar(m0_prior_mean, abs(m0_prior_mean)),
    }
```

The factors above are initial weak-prior choices, not universal constants.
Save the prior centers and widths with the analysis results.

#### Fit one candidate window

`fit_correlator()` is a low-level helper used by `scan_fit_windows()`. Use the
common prior centers and the first point in each candidate window to construct
the numerical starting point, following the same initialization rule for every
candidate:

```python
def fit_correlator(
    time,
    correlated_data,
    tmin,
    tmax,
    channel_type,
    nt,
    mass_scale,
    prior,
    svdcut,
):
    fit_mask = (time >= tmin) & (time <= tmax)
    fit_time = time[fit_mask]
    fit_data = correlated_data[fit_mask]

    mass_lattice_initial = gv.mean(prior["m0"]) / mass_scale

    if channel_type == "meson":
        unit_correlator = (
            np.exp(-mass_lattice_initial * fit_time[0])
            + np.exp(-mass_lattice_initial * (nt - fit_time[0]))
        )
        model = lambda t, p: meson_model(t, p, nt, mass_scale)
    else:  # confirmed baryon channel
        unit_correlator = np.exp(-mass_lattice_initial * fit_time[0])
        model = lambda t, p: baryon_model(t, p, mass_scale)

    A0_initial = gv.mean(fit_data[0]) / unit_correlator

    p0 = {
        "A0": A0_initial,
        "m0": gv.mean(prior["m0"]),
    }

    fit = lsqfit.nonlinear_fit(
        data=(fit_time, fit_data),
        prior=prior,
        p0=p0,
        fcn=model,
        svdcut=svdcut,
    )

    fitted_mass = fit.p["m0"]
    mass = float(gv.mean(fitted_mass))
    mass_error = float(gv.sdev(fitted_mass))
    result = {
        "window": [int(tmin), int(tmax)],
        "n_points": int(fit_time.size),
        "value": mass,
        "error": mass_error,
        "relative_error": mass_error / abs(mass) if mass != 0 else None,
        "chi2_dof": float(fit.chi2 / fit.dof) if fit.dof != 0 else None,
        "Q": float(fit.Q),
        "status": "success",
        "failure_reason": None,
        "stability_proxy": None,
        "score": None,
    }
    return fit, result
```

Pass the sliced correlated `gvar` object directly as `fit_data`; do not rebuild
it from the covariance diagonal. Keep the actual initialization formula, but
do not add a positive-initial-amplitude assertion. A numerical fitting failure
belongs to that attempted window; record it without switching to another model,
prior or uncorrelated fit.

Use template candidate names from the start: `window`, `value`, `error`,
`score`, `status`, and `failure_reason`. The helper returns the computed
values; the scan assigns the final candidate status after one eligibility
assessment. `success` then means it meets the existing numerical candidate
conditions, not that the physical conclusion is established. Do not add
another mass/diagnostics exception block in this helper or the output code.


#### Scan, compare, and select

`scan_fit_windows()` is the controlling function for this entire section. It
must enumerate a deterministic, explicitly recorded set of inclusive candidate
windows `[tmin, tmax]`, call `fit_correlator()` for every window, compute the
comparison metrics and scores below, and return

```python
selected_fit, selected_result, shortlisted_results, all_candidates, prior_summary = (
    scan_fit_windows(...)
)
```

The `selected_fit` object must be the fit already obtained for the selected
window; do not perform an unrelated second fit afterward. Fit every candidate
with the same correlator data, model, prior, covariance treatment,
initialization rule, and SVD cut. Keep computational completion, score
availability, and physical validity distinct. Do not impose hard acceptance
thresholds on `Q`, `chi2_dof`, or neighboring-window agreement.

Keep the preferred window, endpoint search ranges, minimum window length,
and SVD cut in the settings section. Use these defaults for this analysis:

```python
preferred_window = [6, 20]
tmin_range = [3, 9]
tmax_range = [17, 23]
min_fit_points = 6
svdcut = 1e-12
```

All bounds are inclusive lattice time indices. Vary the endpoints independently
so windows can shift, shrink, or expand around `[6, 20]`. The preferred window
defines the search neighborhood; it receives no scoring bonus. These are
explicit analysis choices, not universal physical constants. Generate every
window satisfying

```python
tmin_range[0] <= tmin <= tmin_range[1]
tmax_range[0] <= tmax <= tmax_range[1]
tmin <= tmax <= nt // 2 - 1
tmax - tmin + 1 >= min_fit_points
```

Require candidate endpoints to exist in the processed time array, retaining
the current common upper limit `Nt/2 - 1` for both channels. Exclude candidates
outside these bounds. Record the preferred window and actual endpoint search
bounds in the results. Do not expand to a full-range search when this local
search cannot select a result.

Keep one record per attempted candidate using the output template names:

- `window = [tmin, tmax]`, `n_points`, `status`, and `failure_reason`;
- `value` (fitted mass), `error` (its uncertainty), `Q`, and `chi2_dof`;
- `relative_error = error / abs(value)` when defined;
- `neighbor_shift_count`, `stability_proxy`, and `max_neighbor_shift_proxy`;
- `diagnostic_components`, `score`, `shortlisted`, and `selected`.

Keep the original numerical eligibility conditions, assessed once in the scan:
the fit must complete with positive degrees of freedom; mass, uncertainty,
`Q`, `chi2_dof` and relative error must be finite, and mass and uncertainty
must be positive. There is no added threshold on `Q` or window agreement.

Save every attempted window before deciding whether it can enter comparisons.
A finite non-positive mass or uncertainty remains in its record, with
`status: failed`, the actual reason and null score. Replace non-finite scalars
with null and record the affected field and NaN/Inf value in the reason; keep
other finite outputs. Do not raise a new exception for each such field.

Only candidates passing this one assessment can be scored or used as neighbors.
Thus preserving an anomalous result does not let it change another candidate's
stability diagnostic. A qualified fit without a usable neighbor remains
`success` with null score and an explanation of the missing comparison. It
cannot be selected. An actual fitting exception retains the window and error
message, without inventing fitted values.

For a candidate `[tmin, tmax]`, compare it with the available fitted windows
`[tmin + 1, tmax]`, `[tmin, tmax - 1]`, and
`[tmin + 1, tmax - 1]`. For each available neighbor passing the same candidate conditions, with a
finite, positive combined uncertainty, calculate

```python
neighbor_shift_proxy = abs(mass_1 - mass_2) / np.hypot(
    error_1, error_2
)
```

Because neighboring fits use the same configurations, their fitted masses are
correlated. The denominator above ignores that cross-fit covariance. Therefore
this quantity is only a normalized shift proxy, not a z-score or significance.
Retain only finite computed shifts in this comparison; explain unavailable
ones rather than assigning zero. Set `stability_proxy` to their mean,
`max_neighbor_shift_proxy` to their maximum,
and record `neighbor_shift_count`. If no comparison is calculable, set both proxy
fields to `None`. Count actual comparisons, not merely existing neighbors.

Turn the three numerical diagnostics into bounded penalty components. These
components are comparison aids, not hard acceptance tests:

- `stability`: `0` for no neighboring-window movement and `1` once the
  normalized shift proxy reaches its reference value;
- `fit_quality`: `0` when `Q >= 0.1`, increasing linearly to `1` as `Q`
  approaches zero. Do not reward already adequate `Q` values for becoming
  still larger;
- `relative_error`: `0` for zero relative error and `1` once the relative
  error reaches 10%.

Use the following initial, explicitly experimental reference values and
weights:

```python
fit_window_weights = {
    "stability": 0.50,
    "fit_quality": 0.30,
    "relative_error": 0.20,
}
stability_reference = 1.0
q_reference = 0.10
relative_error_reference = 0.10
fit_window_shortlist_size = 6
```

Do not include `tmin`, `tmax`, or window length directly in the score: neither
earlier, later, shorter, nor longer windows are intrinsically preferable for a
one-state fit. Use `chi2_dof` as a reported diagnostic rather than a score
component. A candidate with `stability_proxy is None` remains in the complete
record but is not eligible for the shortlist because it lacks the
neighboring-window evidence needed by the main diagnostic.

The following complete scan example uses the earlier prior and fitting helpers.
It retains a small exception to carry accumulated evidence to the output
boundary. Fixed settings are explicit arguments, not a generic configuration
interface; the plan and code critique review them. Weighted summation stays
inside the scan, with no separate scoring wrapper.

```python
class WindowSelectionError(ValueError):
    def __init__(self, message, candidates, prior_summary):
        super().__init__(message)
        self.candidates = candidates
        self.prior_summary = prior_summary


def scan_fit_windows(
    time, correlated_data, meff_time, meff_mean, channel_type, nt,
    mass_scale, tmin_range, tmax_range, min_fit_points, svdcut,
    weights, stability_reference, q_reference, relative_error_reference,
    shortlist_size=6,
):
    windows = [
        (a, b)
        for a in range(tmin_range[0], tmin_range[1] + 1)
        for b in range(tmax_range[0], tmax_range[1] + 1)
        if a in time and b in time
        and a <= b <= nt // 2 - 1 and b - a + 1 >= min_fit_points
    ]
    all_candidates, prior_summary = [], {}
    if not windows:
        raise WindowSelectionError("No admissible local fit windows", [], {})

    try:
        centers = estimate_prior_centers(
            time, correlated_data, meff_time, meff_mean,
            min(a for a, b in windows), max(b for a, b in windows),
            channel_type, nt, mass_scale,
        )
        prior = make_fit_prior(*centers)
    except (ValueError, FloatingPointError) as error:
        raise WindowSelectionError(str(error), [], prior_summary) from error
    prior_summary = {
        name: {"mean": float(gv.mean(value)), "sdev": float(gv.sdev(value))}
        for name, value in prior.items()
    }

    fits_by_window = {}
    for a, b in windows:
        candidate = {
            "window": [a, b], "n_points": b - a + 1,
            "status": "failed", "failure_reason": None,
            "value": None, "error": None, "Q": None, "chi2_dof": None,
            "relative_error": None, "neighbor_shift_count": 0,
            "stability_proxy": None, "max_neighbor_shift_proxy": None,
            "diagnostic_components": None, "score": None,
            "shortlisted": False, "selected": False,
        }
        try:
            fit, computed = fit_correlator(
                time, correlated_data, a, b, channel_type,
                nt, mass_scale, prior, svdcut,
            )
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
            candidate["failure_reason"] = f"{type(error).__name__}: {error}"
        else:
            candidate.update(computed)
            # One assessment of the original candidate conditions; retain evidence.
            problems = []
            for field in ("value", "error", "Q", "chi2_dof", "relative_error"):
                value = candidate[field]
                if value is None or not np.isfinite(value):
                    problems.append(f"{field}={value!r} is unavailable or non-finite")
                    candidate[field] = None
            for field in ("value", "error"):
                if candidate[field] is not None and candidate[field] <= 0:
                    problems.append(f"{field}={candidate[field]!r} must be positive")
            if fit.dof <= 0:
                problems.append(f"dof={fit.dof} must be positive")
            candidate["status"] = "failed" if problems else "success"
            candidate["failure_reason"] = "; ".join(problems) if problems else None
            if not problems:
                fits_by_window[(a, b)] = fit
        all_candidates.append(candidate)

    by_window = {
        tuple(c["window"]): c for c in all_candidates if c["status"] == "success"
    }
    if not by_window:
        raise WindowSelectionError("No valid fit-window candidates", all_candidates, prior_summary)

    for (a, b), candidate in by_window.items():
        shifts = []
        for neighbor_window in ((a + 1, b), (a, b - 1), (a + 1, b - 1)):
            neighbor = by_window.get(neighbor_window)
            if neighbor is None:
                continue
            denominator = np.hypot(candidate["error"], neighbor["error"])
            if denominator > 0 and np.isfinite(denominator):
                shift = abs(candidate["value"] - neighbor["value"]) / denominator
                if np.isfinite(shift):
                    shifts.append(float(shift))
                    continue
            candidate.setdefault("limitations", []).append(
                f"Normalized shift unavailable for neighbor {list(neighbor_window)}"
            )
        candidate["neighbor_shift_count"] = len(shifts)
        if not shifts:
            candidate.setdefault("limitations", []).append("No usable neighboring-window comparison")
            continue
        candidate["stability_proxy"] = float(np.mean(shifts))
        candidate["max_neighbor_shift_proxy"] = max(shifts)
        components = {
            "stability": min(candidate["stability_proxy"] / stability_reference, 1.0),
            "fit_quality": max(0.0, min((q_reference - candidate["Q"]) / q_reference, 1.0)),
            "relative_error": min(candidate["relative_error"] / relative_error_reference, 1.0),
        }
        candidate["diagnostic_components"] = components
        candidate["score"] = sum(weights[name] * components[name] for name in weights)

    scored = [c for c in by_window.values() if c["score"] is not None]
    if not scored:
        raise WindowSelectionError(
            "No candidates with neighboring-window evidence", all_candidates, prior_summary
        )
    ordered = sorted(scored, key=lambda c: (
        c["score"], c["stability_proxy"], -c["Q"], c["relative_error"], *c["window"]
    ))
    best_by_tmin = {}
    for candidate in ordered:
        best_by_tmin.setdefault(candidate["window"][0], candidate)
    shortlisted = list(best_by_tmin.values())[:min(shortlist_size, 6)]
    for candidate in shortlisted:
        candidate["shortlisted"] = True
    selected = shortlisted[0]
    selected["selected"] = True
    return (
        fits_by_window[tuple(selected["window"])], selected,
        shortlisted, all_candidates, prior_summary,
    )
```

The single candidate assessment replaces the repeated mass/diagnostic exception
blocks; do not reproduce it in the low-level fitting helper or serializer.
The clipping in the score defines the original penalties, not repairs to fitted
values. The fixed field names, weights and references are reviewed before
execution, without a second runtime parameter-validation layer.

Catch expected numerical failures only around the fit operation as shown.
Do not broaden the catch to all exceptions or wrap plotting and report writing
inside it. Code critique must distinguish implementation errors from genuine
fitting failures; the exception type alone does not establish a data problem.

For each distinct `tmin`, first retain the window with the smallest diagnostic
score. Then retain at most six of those representatives. These are distinct
candidate lower bounds, not automatically established physical plateaus.
If fewer than six representatives remain, use those available and state the
limited comparison evidence in `limitations`. No eligible candidates means
the analysis cannot select a final result; do not choose an unscored fallback.
The lowest-scoring representative is the deterministic final selected result;
the report explains, rather than overrides, that selection.
Resolve an exact tie using, in order, lower `stability_proxy`, higher `Q`, lower
`relative_error`, then `window[0]` and `window[1]`. The example above implements
this order and reuses the fitted object already obtained for the winner.

The diagnostic score narrows the comparison; it is not a proof that its first
entry is physically superior. Save the complete candidate set, the available
shortlist, raw metrics, component penalties, reference values, weights, and
final scores. In the final report, include a compact table of the available
shortlisted windows with at least `tmin`, `tmax`, mass with uncertainty, `Q`,
`chi2_dof`, `stability_proxy`, `relative_error`, and `score`.
Explicitly identify the selected window and explain its choice by comparing
these diagnostics with the other available candidates. Describe clustering of
windows and numerical agreement of the fitted masses using recorded metrics. Do not
turn the normalized shift proxies into significance tests or claim that a
small score difference establishes a unique physical optimum.

Preserve accumulated candidate records and the common prior at the output
boundary if selection cannot complete. Write the supplied results template with
`status: failed`, the actual reason and null unavailable estimates, then exit
unsuccessfully. Before any fit was attempted, the candidate list is empty.
A concise returned outcome or a small exception carrying existing records is
sufficient; do not add a general exception hierarchy or duplicate failure
reporting at every helper.

### Figures

For a selected result, generate exactly two diagnostic figures from the quantities already computed
by the analysis. Do not refit the data or recompute an alternative effective
mass inside the plotting function.

1. `correlator_fit.png`: plot the processed correlator mean with its jackknife
   uncertainty and overlay the selected one-state fit with a one-standard-
   deviation band over the selected fit window.
2. `effective_mass_fit.png`: plot the jackknife log-ratio effective mass and
   overlay the selected fitted mass with a one-standard-deviation band over the
   selected fit window.

Follow the notebook convention of open data markers, a blue data series, and a
red fit band. Label the time axis as `t/a`; label the mass axis with the unit
actually used. Put the channel name and selected inclusive window in each
title. Use a logarithmic correlator axis only when all plotted central values
and the lower edge of the fit band are positive; otherwise retain a linear
axis rather than dropping or taking the absolute value of data points.

Choose a clear plotting function interface that accepts the already-computed
data, selected fit and result record. Its exact signature and Matplotlib
layout are implementation choices. Use the same one-state model and selected
fit parameters for the fit curve, with GVar uncertainty propagation for the
band; do not compute a new covariance or fit in the plotting function.

Reuse the selected record's `value`, `error`, and `window` for annotations and
the mass band. Shared style settings can be reused, but a plotting framework
or an extra adapter for each figure is unnecessary. Ordinary `errorbar` and
`fill_between` calls are sufficient. Save and close both figures in the
provided directory; no directory or channel-enum checks are needed here.

The horizontal fitted-mass band is a comparison reference, not proof that a
finite-time log-ratio curve is flat. In particular, preserve the distinction
between the periodic-meson correlator model and the log-ratio diagnostic.

### Numerical outputs and scientific report

Use the numerical objects already produced by the analysis. Present the
selected fitted mass and uncertainty, inclusive fit window, `Q`,
`chi2/dof`, prior and SVD-cut choices, and the available shortlisted windows with
their comparison diagnostics.

Explain why the final window was selected, how its mass compares with the other
candidates and the effective-mass behavior, and whether the candidates cluster
in one region. State clearly that the diagnostic score does not prove
ground-state saturation and that this one-state analysis does not include a
separate fit-window systematic uncertainty.

Generate numerical outputs from the already-computed objects rather than
manually re-entering values or performing a new fit. Follow the surrounding
workflow's supplied `results_template.json` strictly; do not omit or rename
its required fields or define a separate schema in this Skill. Record the data
summary, actual analysis settings, selected fit, all attempted candidates,
and selection reason. Do not add a separate data-mapping or path inventory.
A path to a separate report or figure does not by itself supply its contents.

Construct each candidate using the template names from the beginning and
reuse it for ranking, the shortlist, and output. Keep fitted objects separately
from their serializable records. Do not maintain a second candidate schema
with `mass`/`mass_error`, `diagnostic_score`, or `valid` merely to translate it
back into `value`/`error`, `score`, and `success` at the end.
The local variables used in formulas may still be called `mass` and
`mass_error`; the goal is to avoid duplicate records, not constrain variable
names. Use `failure_reason` for fitting failures.

The template's `error` is a numerical uncertainty, never an exception message.
For a completed but unscored fit, retain its available values and diagnostics
with null `score`; set `stability_proxy` to null only if that comparison is
unavailable. Explain the missing evidence in `limitations`.
Use null for other unavailable values and explain material gaps. Keep every
attempted candidate in `window_selection.candidates`, including failed fits;
the shortlist is a subset, not a replacement for this record. Additional
candidate diagnostics may preserve `shortlisted`, `selected`, raw metrics,
and score components without changing the required template fields.

Set `window_selection.preferred_window` to `[6, 20]`. In `search_bounds`, record
the actual admissible endpoint ranges as `{"tmin": [lower, upper],
"tmax": [lower, upper]}`, or null when no window is admissible. Describe the
endpoint policy, score weights/reference values, and ranking in
`selection_rule`. The final `value`, `error`, and `fit` must come from the
selected candidate, not the preferred window or a fresh fit. Record the shared
prior in `settings.prior`, the SVD cut in `settings.svdcut`, and preprocessing
and real-component selection in `settings.preprocessing`. The current
resampling method is delete-one jackknife over
configurations; a template field allowing another method does not implement it.

Write the report, figure titles, axis labels, and captions in English, preserving
original identifiers. Distinguish observations from interpretation, describe
missing evidence explicitly, and include the required LQCDMaster citation.

### Evidence handoff to the paper writer

`results.json` carries the actual data facts, settings, all attempted windows,
comparison metrics, selection reason and limitations. Write these from the
existing records, using native Python scalars at the points of extraction;
do not add a general recursive serializer for arbitrary objects.

The current workflow still requires `report.md`. Keep it a concise handoff
of the method used, selection evidence and material limitations, assembled
from the same records. Do not embed a second full manuscript in Python or
construct independent copies of numerical tables. The paper writer develops
the final scientific narrative from the supplied evidence. A path to a file
is not a substitute for that evidence. Removing this intermediate file is a
separate interface change and is not part of this draft.

### Scientific review, not another runtime validator

During code and report critique, verify that the analysis used the selected
dataset, the specified preprocessing, and the full jackknife covariance. The
selected result must be one of the fits already produced during the candidate
scan; do not perform a different final refit. Preserve failed-window records
and available diagnostics when terminating an unsuccessful analysis. Do not
turn a partial or failed analysis into a numerical conclusion, relax the
selection policy silently, or invent a mass to satisfy a workflow retry.

These are review responsibilities, not instructions to generate another set of
runtime assertions. Code review assesses the implementation; report review
assesses the executed evidence and the strength of the scientific conclusions.
