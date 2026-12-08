---
name: lqcd-workflow
description: >
  Primary end-to-end Lattice QCD workflow router for PyQUDA computation,
  Slurm submission, and correlator analysis. Orchestrates task classification,
  ensemble preset lookup via mcp__lqcd_tools__get_ensemble_preset, physics
  derivation (lqcd-physics-correlator / pyquda-gauge), deterministic Wick
  contraction codegen via mcp__lqcd_tools__generate_*, flat PyQUDA script
  authoring (pyquda-tool), Slurm script rendering via
  mcp__lqcd_tools__render_slurm_script, and mandatory static verification via
  mcp__lqcd_tools__verify_lqcd_script. Trigger on any Lattice QCD computation
  request: 2pt local/nonlocal correlators, 3pt meson/baryon form factors or
  matrix elements, multi-hadron correlators, Wilson loops, pure-gauge
  measurements, PyQUDA scripts, or cluster job setup.
---

# LQCD Master Workflow

## Purpose

Route any Lattice QCD computation or analysis task from physics specification
to verified, cluster-ready code using the bundled `lqcd-master` skills and
deterministic `lqcd_tools` MCP server (`mcp__lqcd_tools__*`).

---

## Autonomous vs. Interactive Rule

- **Proceed directly without blocking** whenever the user prompt already
  specifies the target observable/channel, ensemble (or lattice parameters),
  and source/smearing/separation choices (e.g., point source at `[0,0,0,0]`,
  stout `(1, 0.125, 4)`, `tseq = 8`). Do **not** pause to ask confirmation
  questions when all essential parameters are already stated or unambiguously
  covered by defaults below.
- **Ask concise clarifying questions ONLY** if genuinely essential physics
  parameters are missing and cannot be inferred (e.g., unknown ensemble/gauge
  path, ambiguous target hadron/channel, or unspecified source type in an
  open-ended interactive session).
- **Default deliverables & physics conventions when unspecified**:
  - **Deliverable filenames**: Write `main.py` for the computation script, and
    `submit.sh` (or `submit_test.sh` / `submit_full.sh` when requested) via
    `mcp__lqcd_tools__render_slurm_script`.
  - **Connected diagrams only** for ALL 2pt and 3pt hadron correlators unless
    the user explicitly requests disconnected quark loops. (Note: for
    `generate_multi_hadron_2pt`, explicitly pass `connected_only=True` when
    computing connected-only correlators because its schema default is `False`.)
  - **No extra smearing**: never add Gaussian/Wuppertal source smearing when a
    point source is specified; never add stout link smearing on pure-gauge
    tasks unless requested.
  - **Standard `.txt` output** written **on rank 0 ONLY** (`if core.getMPIRank() == 0:`)
    directly in the run directory (no header when requested, `%.16e` precision,
    explicit integer index columns + both `Re` and `Im` for complex correlators,
    full time axis `t = 0..T-1` for 2pt and 3pt unless a shorter window is
    explicitly specified).

---

## Mandatory 7-Step End-to-End Procedure

Follow these steps in order for every LQCD calculation:

### Step 1 — Classify the Task

Identify the task category and load the matching specialist skill(s):

| Category | `verify_lqcd_script` `task_type` | Specialist Skill(s) | Contraction MCP Tool |
|---|---|---|---|
| Local meson / baryon 2pt | `"2pt_local"` | `lqcd-physics-correlator` + `pyquda-tool` | `generate_meson_2pt` or `generate_baryon_2pt` |
| Nonlocal Wilson-line 2pt | `"2pt_nonlocal"` | `lqcd-physics-correlator` + `pyquda-tool` | `generate_meson_2pt(..., nonlocal=True)` |
| Meson 3pt sequential source | `"3pt_meson"` | `lqcd-physics-correlator` + `pyquda-tool` | `generate_meson_3pt` |
| Baryon 3pt sequential source | `"3pt_baryon"` | `lqcd-physics-correlator` + `pyquda-tool` | `generate_baryon_3pt` |
| Multi-hadron 2pt | `"multi_hadron_2pt"` | `lqcd-physics-correlator` + `pyquda-tool` | `generate_multi_hadron_2pt` |
| Pure-gauge (Wilson/Polyakov/$Q$) | `"wilson_loop"` | `pyquda-gauge` | *(none — pure gauge)* |
| Correlator fitting / statistics | `"analysis"` | `lqcd-physics-spectrum` + `lqcd-analysis` | *(none — post-processing)* |
| Non-standard / freeform LQCD | *(**omit `task_type`**!)* | `lqcd-physics-correlator` + `pyquda-tool` | Use `generate_*` where applicable |

> **Important**: `freeform` is NOT in `verify_lqcd_script`'s `task_type` enum.
> For non-standard workflows, omit `task_type` when calling `verify_lqcd_script`.

### Step 2 — Resolve Ensemble Parameters via MCP (NEVER Guess!)

- Call `mcp__lqcd_tools__get_ensemble_preset` (with `preset="C24P29"`, etc., or
  omitted to list available ensembles).
- Read valence quark masses from the returned **`quark_mass`** dict:
  `res["quark_mass"]["light"]`, `res["quark_mass"]["strange"]`,
  `res["quark_mass"]["charm"]`, and optional `res["quark_mass"].get("bottom")`
  *(not every ensemble configures a bottom mass — e.g., `C24P29` has `bottom: 1.5`,
  while `F32P30` omits `bottom`)*.
- Also use the returned `clover`, `xi_0`, `multigrid`, `dimensions`,
  `process_grid`, `mpi_num`, `t_boundary`, and `recommended_tolerances`
  (`light/strange: 1e-10`, `charm/bottom: 1e-14`).
- **CRITICAL TRAP**: NEVER copy quark masses from a `.lime` filename! On
  `C24P29` the filename contains sea mass `ms-0.2400`, whereas the **valence**
  strange quark mass in `quark_mass["strange"]` is **`-0.2356`**.
- Preset lookup precedence: explicit `presets_path` > `LQCD_ENSEMBLE_PRESETS` >
  `./.lqcd-ensembles.yaml` > bundled `lqcd_tools/data/ensemble_presets.yaml`.
- If inspecting a custom local `.lime` file, call
  `mcp__lqcd_tools__probe_gauge_header(path="<absolute-path>")`.

### Step 3 — Confirm Physics & Conventions

- For hadronic tasks (`2pt_*`, `3pt_*`, `multi_hadron_2pt`), apply
  `lqcd-physics-correlator`:
  - **DeGrand-Rossi bitmasks**: `gamma(1)=gx`, `gamma(2)=gy`, `gamma(4)=gz`,
    `gamma(8)=gt`, `gamma(15)=g5`. **`gamma(3) = gx*gy != gz`!**
  - **Connected-only default**: do NOT compute stochastic disconnected loops
    unless explicitly asked.
  - **Fermi statistics for identical-flavor diquarks** (`uu`, `dd`, `ss`, `cc`):
    $C\gamma_5$ vanishes identically; use `Cg1` (`C @ gx`) as specified.
  - **3pt dagger rule**: Meson 3pt uses **ONE dagger** (NEVER dagger `B`:
    antiquark-spectator daggers `prop_seq`, while quark-spectator leaves
    `prop_seq` forward and daggers `prop_fwd` with reversed trace); Baryon 3pt
    uses **TWO daggers** (dagger on `B`, then dagger on `prop_seq`).
  - **`tseq` semantics**: `tseq` passed to `source.sequential12(B, tseq)` is the
    **absolute global sink timeslice** `(t_src + t_sep) % latt_size[3]` (equals
    `t_sep` when `t_src = 0`; use global `latt_size[3]`, NOT local `latt_info.Lt`).
- For pure-gauge tasks (`wilson_loop`), apply `pyquda-gauge` (skip Dirac
  operators and fermion inversions completely).
- For fitting / statistical analysis tasks, apply `lqcd-physics-spectrum` and
  `lqcd-analysis` (never mix data generation and fitting in one script).

### Step 4 — Generate ALL Hadronic Contractions via Typed MCP Tools

- **MANDATORY**: Call the exact typed MCP tool for every hadronic contraction
  (see `references/mcp_tools.md` for full schemas and emitted variable names):
  - `mcp__lqcd_tools__generate_meson_2pt` $\to$ emits `c2_local` (caller gathers)
  - `mcp__lqcd_tools__generate_baryon_2pt` $\to$ emits `c2_local` (caller gathers)
  - `mcp__lqcd_tools__generate_meson_3pt` $\to$ emits `three_pt_local` + **already-gathered `C3_t`**
  - `mcp__lqcd_tools__generate_baryon_3pt` $\to$ emits `three_pt_local` + **already-gathered `C3_t`**
  - `mcp__lqcd_tools__generate_multi_hadron_2pt` $\to$ emits `two_pt_local` + **already-gathered `two_pt_result`** (pass `connected_only=True` for connected-only!)
- **NEVER hand-write Wick contractions or einsum strings.**
- **NEVER edit, transpose, or rewrite generated contraction index strings or
  signs.** Keep the emitted variable names (`c2_local`, `C3_t`, `two_pt_result`)
  and NEVER double-gather already-gathered outputs (`C3_t`, `two_pt_result`)!
- Never import `lqcd_tools` inside runtime `main.py` — paste the generated
  contraction code verbatim as plain Python.

### Step 5 — Write Flat, Single-File `main.py`

Follow `pyquda-tool` (hadronic) or `pyquda-gauge` (pure-gauge):

- Flat, top-to-bottom sequential script: parameters hardcoded at top, **no
  `main()`**, **no helper functions or classes**, **no `argparse`**, **no
  `logging`**, **no `try/except` wrappers**, **no analysis/fitting code**.
- Enforce all PyQUDA invariants:
  - `from pyquda_utils import core, io, gamma, source` and
    `from pyquda_utils.core import X, Y, Z, T`.
  - **NEVER** `from pyquda_plugins import pycontract` (circular import crash).
  - Always convert CuPy GPU arrays explicitly via `.get()` or
    `array.arrayAsNumpy(x, backend="cupy")` before `core.gatherLattice(...)`,
    `np.asarray(...)`, or host file I/O.
  - `core.gatherLattice(...)` MUST execute **outside** `with dirac.useGauge(...)`
    and `with gauge_raw.use()`.
  - `covDev(...)` MUST execute **inside** `with gauge_raw.use() as dirac_shift:`
    on the **unsmeared** `gauge_raw` copy, streaming one `z` step at a time.
  - Local temporal arrays use `latt_info.Lt`, NEVER global `latt_size[3]`.
  - Never perform scalar truth checks on `inv_param.true_res` (12-element array).
  - Write `.txt` output on **rank 0 ONLY** (`if core.getMPIRank() == 0:`),
    saving full `t = 0..T-1` for 2pt/3pt unless a shorter window is explicitly
    requested, with integer index columns + both `Re` and `Im` at `%.16e`.

### Step 6 — Render Slurm Scripts via MCP (When Requested)

- Call `mcp__lqcd_tools__render_slurm_script` with the matching `preset` and
  `mode` (`"test"` or `"full"`) to write `submit.sh` (or `submit_test.sh` /
  `submit_full.sh`).
- **CRITICAL `args` rule**: Omit `args` to auto-populate `[resource_path, default_cfg]`
  (test) or `[resource_path, "${SLURM_ARRAY_TASK_ID}"]` (full array), OR pass
  an explicit 2-element list (e.g., `args=["~/.cache", "10000"]`). NEVER pass
  `args=[]` (that removes both runtime CLI arguments!).
- Guarantees `nodes * ntasks_per_node == #SBATCH -n == mpirun -n == prod(process_grid)`.

### Step 7 — Mandatory Static Verification Before Finishing

- **ALWAYS call `mcp__lqcd_tools__verify_lqcd_script`** on the generated
  `main.py` (prefer passing inline `main_program` string, or an absolute
  `main_program_path` / explicit `workspace_root`, because the MCP server runs
  with `cwd` at the plugin root!) and any rendered Slurm script
  (`test_submit_script` / `full_submit_script`):
  - Pass `task_type` (one of the 7 valid enum values; **omit** for `freeform`),
    `ensemble_preset`, and `expected_einsum_substrings` (verbatim strings from
    Step 4).
- **Fix EVERY reported error** and re-run `verify_lqcd_script` until `ok == True`
  with zero errors.

---

## Reference Material

- `references/mcp_tools.md` — Exact schema-verified parameter tables, emitted
  variable names, gamma aliases, config precedence, and examples for all 9
  `mcp__lqcd_tools__*` tools.
