# `lqcd_tools` MCP Tool Reference

All 9 deterministic tools are exposed by the bundled `lqcd_tools` MCP server as
`mcp__lqcd_tools__<tool_name>` with read-only annotations (`readOnlyHint: true`).

> **Path-resolution rule**: The MCP server runs with `cwd` at the installed
> plugin root. Whenever passing a user filesystem path (`presets_path`,
> `cluster_config_path`, `main_program_path`, `test_submit_script_path`,
> `full_submit_script_path`, `probe_gauge_header.path`), either
> pass an **absolute path** or supply `workspace_root` (which **MUST be an
> absolute directory path** — relative values like `"."` are rejected! — used to
> resolve relative paths, relative env overrides, and project-local
> `.lqcd-ensembles.yaml` / `.lqcd-master.yaml` overrides). For
> `verify_lqcd_script`, passing inline `main_program` source avoids path
> resolution altogether.

---

## 1. Ensemble & Gauge Inspection Tools

### `mcp__lqcd_tools__get_ensemble_preset`
Look up verified ensemble parameters (valence quark masses, clover action,
multigrid aggregation, process grid, MPI rank count, recommended per-flavor
solver tolerances, stout smearing defaults).

| Parameter | Type | Required / Default | Notes |
|---|---|---|---|
| `preset` | `string` | optional (omitted) | Ensemble name (e.g., `"C24P29"`, `"F32P30"`, `"G36P29"`, `"H48P32"`, `"C48P14"`, `"C32P23"`, `"F32P21"`). Omit to list all presets. |
| `presets_path` | `string` | optional (omitted) | Custom YAML override path (absolute, or relative to `workspace_root`). |
| `cluster_config_path` | `string` | optional (omitted) | Custom cluster YAML override path (absolute, or relative to `workspace_root`). |
| `workspace_root` | `string` | optional (omitted) | Absolute workspace directory used to resolve relative paths and project-local `.lqcd-ensembles.yaml` / `.lqcd-master.yaml`. |

**Config lookup precedence**:
- Presets: explicit `presets_path` > `LQCD_ENSEMBLE_PRESETS` > `./.lqcd-ensembles.yaml` > bundled `lqcd_tools/data/ensemble_presets.yaml`.
- Cluster: explicit `cluster_config_path` > `LQCD_CLUSTER_CONFIG` > `./.lqcd-master.yaml` > `~/.config/lqcd-master/cluster.yaml` > bundled `lqcd_tools/data/default_cluster.yaml`.

**Literal response access (CRITICAL)**:
Masses are nested under `quark_mass`, and `bottom` is only present on ensembles
that define it (e.g., `C24P29` has `bottom: 1.5`; `F32P30` has no `bottom` key):
```python
# Returned JSON fields from get_ensemble_preset(preset="C24P29"):
m_l = res["quark_mass"]["light"]      # -0.2770
m_s = res["quark_mass"]["strange"]    # -0.2356  (VALENCE! Never sea -0.2400 from .lime filename!)
m_c = res["quark_mass"]["charm"]      #  0.4159
m_b = res["quark_mass"].get("bottom") #  1.5 on C24P29; None on ensembles without bottom
tol_l = res["recommended_tolerances"]["light"]   # 1e-10
tol_c = res["recommended_tolerances"]["charm"]   # 1e-14
```

### `mcp__lqcd_tools__probe_gauge_header`
Inspect a local LIME gauge configuration binary header without reading link payloads.

| Parameter | Type | Required / Default | Notes |
|---|---|---|---|
| `path` | `string` | **required** | Path to `.lime` / SciDAC / ILDG gauge file (absolute, or relative to `workspace_root`). Returns container type, format (`ildg`/`chroma_qio`), recommended reader, geometry `[Lx, Ly, Lz, Lt]`, and record previews. |
| `workspace_root` | `string` | optional (omitted) | Absolute workspace directory used to resolve a relative `path`. |

---

## 2. Contraction & Einsum Generation Tools

> **Rule**: Call these tools for ALL hadronic contractions. Paste returned
> contraction code verbatim into `main.py` — NEVER hand-edit einsum index labels
> or signs, NEVER import `lqcd_tools` in runtime `main.py`, and match the exact
> emitted output variable (`c2_local` vs. already-gathered `C3_t` / `two_pt_result`).

### Supported Gamma Aliases (Strict Validation)
All contraction tools accept canonical names and standard aliases and raise an
explicit error on unknown or incomplete names (e.g., `"g5@"` is rejected):
- Identity: `"I"`, `"I4"`, `"g0"`, `"gamma0"`, `"gamma_0"`
- Single gammas: `"g1"`/`"gamma1"`/`"gx"`/`"gamma_x"`, `"g2"`/`"gamma2"`/`"gy"`/`"gamma_y"`, `"g3"`/`"gamma3"`/`"gz"`/`"gamma_z"`, `"g4"`/`"gamma4"`/`"gt"`/`"gamma_t"`, `"g5"`/`"gamma5"`/`"gamma_5"`
- Composite / axial: `"g1g5"`–`"g4g5"`, `"gxg5"`–`"gtg5"`, `"gamma_x@gamma_5"`, `"gamma_t@gamma_5"`, etc.
- Charge conjugation / diquark: `"Cmat"`, `"C"`, `"Cg5"`, `"Cg1"`–`"Cg4"`, `"g1C"`, `"C@gamma_5"`, `"C@gamma_x"`
- Spatial vector average alias (`generate_meson_2pt` only): `"vector"` (expands to `["gamma_x", "gamma_y", "gamma_z"]` = `[gamma(1), gamma(2), gamma(4)]`)

### `mcp__lqcd_tools__generate_meson_2pt`
Emits local CuPy variable **`c2_local`** (caller gathers `C_t = core.gatherLattice(c2_local.get(), [0, -1, -1, -1])`).

| Parameter | Type | Required / Default | Notes |
|---|---|---|---|
| `antiquark` | `string` | **required** | Barred flavor $\bar{q}_1$ in $\mathcal{O} = \bar{q}_1\Gamma q_2$. |
| `quark` | `string` | **required** | Unbarred flavor $q_2$ in $\mathcal{O} = \bar{q}_1\Gamma q_2$. |
| `gamma_snk` | `string \| array[string]` (`minItems: 1`) | `"gamma5"` | Sink gamma name, `"vector"` for spatial `[Gx, Gy, Gz]` average, or non-empty list of gamma names (`minItems: 1`). |
| `gamma_src` | `string \| array[string]` (`minItems: 1`) | `"gamma5"` | Source gamma name, `"vector"`, or non-empty list (`minItems: 1`; Dirac adjoint $-\Gamma_\text{src}^D$ handled automatically). |
| `nonlocal` | `boolean` | `false` | If `true`, emits contraction using shifted quark propagator `prop_<q>_shift` (never shift antiquark). |
| `connected_only` | `boolean` | `true` | Connected diagram only (default). Passing `false` on flavor-diagonal mesons returns a structured unsupported error while disconnected loop estimators are unimplemented. |

### `mcp__lqcd_tools__generate_baryon_2pt`
Emits tensor definitions and local CuPy variable **`c2_local`** (caller gathers `C_t = core.gatherLattice(c2_local.get(), [0, -1, -1, -1])`).

| Parameter | Type | Required / Default | Notes |
|---|---|---|---|
| `quark_a`, `quark_b`, `quark_c` | `string` | **required** | Baryon flavors in $\epsilon^{abc}(q_a^T \Gamma_\text{dq} q_b)(\Gamma_c q_c)$. |
| `diquark_gamma` | `string` | `"Cg5"` | Sink (and default source) diquark gamma (`"Cg1"` required for identical `uu`/`dd`/`ss`/`cc`; `"Cg5"` returns Fermi-statistics error!). |
| `diquark_gamma_src` | `string` | optional (omitted) | Optional source diquark gamma override (e.g., `"g1C"` = `gamma_x@C`). |
| `c_gamma` | `string` | `"I4"` | Sink (and default source) gamma acting on `quark_c`. |
| `c_gamma_src` | `string` | optional (omitted) | Optional source `c_gamma` override. |
| `projector` | `string` | `"P_plus"` | Enum: `"P_plus"`, `"P_minus"`, or `"I4"`. |

### `mcp__lqcd_tools__generate_meson_3pt`
Handles BOTH antiquark-spectator (dagger `prop_seq`) and quark-spectator
(dagger `prop_fwd`, forward `prop_seq`) ONE-dagger topologies. Emits
`three_pt_local` AND **already-gathered `C3_t`** (save `C3_t` directly on rank 0!).

| Parameter | Type | Required / Default | Notes |
|---|---|---|---|
| `src_antiquark`, `src_quark` | `string` | **required** | Source meson $\bar{q}_1 \Gamma_\text{src} q_2$. |
| `snk_antiquark` (alias `sink_antiquark`) | `string` | **required** | Sink meson barred antiquark flavor (provide one of the two names). |
| `snk_quark` | `string` | **required** | Sink meson unbarred quark flavor. |
| `current_antiquark` | `string` | **required** | Outgoing/barred flavor $\bar{q}_f$ in $J = \bar{q}_f \Gamma_\text{cur} q_i$ (e.g., `"s"` for $c \to s$). |
| `current_quark` | `string` | **required** | Incoming/unbarred flavor $q_i$ in $J = \bar{q}_f \Gamma_\text{cur} q_i$ (e.g., `"c"` for $c \to s$). |
| `gamma_snk`, `gamma_src` | `string` | `"gamma5"` | Sink and source meson gamma matrices. |
| `gamma_cur` (alias `current_gamma`) | `string` | `"gamma1"` | Current gamma (e.g., `"gamma_x"`, `"g1g5"`, `"gamma_x@gamma_5"`). |
| `tseq` | `integer \| string` | `8` | **Absolute global sink timeslice** passed to `source.sequential12(B, tseq)` (`(t_src + t_sep) % latt_size[3]`, using global `latt_size[3]` — NOT local `latt_info.Lt`; nonnegative int or single non-keyword identifier). |
| `connected_only` | `boolean` | `true` | Connected diagrams only (passing `false` when disconnected loops exist returns structured unsupported error). |

### `mcp__lqcd_tools__generate_baryon_3pt`
Generates complete TWO-dagger sequential-source pipeline. Emits
`three_pt_local` AND **already-gathered `C3_t`** (save `C3_t` directly on rank 0!).

| Parameter | Type | Required / Default | Notes |
|---|---|---|---|
| `src_a`, `src_b`, `src_c` | `string` | **required** | Source baryon quark flavors. |
| `snk_a`, `snk_b`, `snk_c` | `string` | **required** | Sink baryon quark flavors. |
| `current_antiquark` | `string` | **required** | Outgoing/barred flavor $\bar{q}_f$ in $J = \bar{q}_f \Gamma_\text{cur} q_i$. |
| `current_quark` | `string` | **required** | Incoming/unbarred flavor $q_i$ in $J = \bar{q}_f \Gamma_\text{cur} q_i$. |
| `gamma_cur` (alias `current_gamma`) | `string` | `"gamma1"` | Current gamma (e.g., `"gamma_x"`, `"g1g5"`). |
| `projector` | `string` | `"P_plus"` | Enum: `"P_plus"` or `"P_minus"`. |
| `diquark_gamma_snk`, `diquark_gamma_src` | `string` | `"Cg5"` | Sink and source diquark gammas. |
| `c_gamma_snk`, `c_gamma_src` | `string` | `"I4"` | Sink and source $c$-quark gammas. |
| `tseq` | `integer \| string` | `8` | **Absolute global sink timeslice** (`(t_src + t_sep) % latt_size[3]`, using global `latt_size[3]` — NOT local `latt_info.Lt`; nonnegative int or single non-keyword identifier). |
| `connected_only` | `boolean` | `true` | Connected diagrams only (`false` returns structured unsupported error if disconnected terms exist). |

### `mcp__lqcd_tools__generate_multi_hadron_2pt`
Returns self-contained code string emitting `two_pt_local` AND **already-gathered
`two_pt_result`** (NEVER call `.get()` or `core.gatherLattice` a second time!).

| Parameter | Type | Required / Default | Notes |
|---|---|---|---|
| `specs` | `array[object]` (`minItems: 1`) | **required** | Non-empty sink hadron specs (`additionalProperties: false` per item — typos like `projetor` are rejected!): allowed keys `type` (`"meson"`\|`"baryon"`\|`"antibaryon"`), `flavors`, `gamma` (meson), `diquark_gamma`, `c_gamma`, `projector` (baryon/antibaryon). |
| `out_name` | `string` | `"multi_hadron"` | Optional label for the correlator comment header. |
| `source_specs` | `array[object]` (`minItems: 1`) | optional (defaults to `specs`) | Optional distinct non-empty source hadron specs (same strict per-item schema with `additionalProperties: false`). |
| `conj_source` | `boolean` | `true` | Conjugate the source multi-hadron product (default `true`). |
| `connected_only` | `boolean` | **`false`** | **Note actual default is `false`!** Explicitly pass `connected_only=True` to omit same-point annihilation diagrams when doing connected-only calculations. |

---

## 3. Cluster Slurm & Static Verification Tools

### `mcp__lqcd_tools__render_slurm_script`
Render a cluster-safe Slurm submission script reconciling
`nodes * ntasks_per_node == #SBATCH -n == mpirun -n == prod(process_grid)`.

| Parameter | Type | Required / Default | Notes |
|---|---|---|---|
| `program` | `string` | `"main.py"` | Target Python entrypoint. |
| `args` | `array[string] \| string` | **omitted (`None`)** | **CRITICAL**: Omit `args` to auto-populate `[resource_path, default_cfg]` (`test`) or `[resource_path, "${SLURM_ARRAY_TASK_ID}"]` (`full` array). Explicitly passing `args=[]` removes BOTH CLI arguments! |
| `job_name` | `string` | `"lqcd_job"` | Slurm `#SBATCH -J`. |
| `time_limit` | `string` | omitted | Defaults to `"00:30:00"` (`test`) or **`"04:00:00"`** (`full`). |
| `preset` | `string` | omitted | Falls back to cluster config `ensemble.preset`, then `"C24P29"`. |
| `mode` | `string` | `"test"` | Enum: `"test"` or `"full"`. |
| `array` | `string` | optional (omitted) | Slurm `--array` range (e.g., `"10000-10850:50"`). |
| `output_dir` | `string` | `"."` | Directory for Slurm logs and execution. |
| `cluster_config_path` | `string` | optional (omitted) | Custom cluster config YAML override (absolute, or relative to `workspace_root`). |
| `presets_path` | `string` | optional (omitted) | Custom ensemble presets YAML override (absolute, or relative to `workspace_root`). |
| `workspace_root` | `string` | optional (omitted) | Absolute workspace directory for resolving relative config paths and project-local overrides. |
| `process_grid` | `array[integer]` (`minItems: 4`) | optional (omitted) | Optional 4-integer MPI process grid override (must divide lattice dims). |

**Examples**:
- Auto-populated default 2-arg launch (`mpirun -n 4 python3 main.py ~/.cache 10000`):
  `render_slurm_script(program="main.py", job_name="pion_2pt", preset="C24P29", mode="test")` *(omit `args`!)*
- Explicit 2-arg launch:
  `render_slurm_script(program="main.py", args=["~/.cache", "10000"], job_name="pion_2pt", preset="C24P29", mode="test")`

### `mcp__lqcd_tools__verify_lqcd_script`
Run full AST, PyQUDA API, physics-domain, Slurm (`bash -n` + MPI/grid check),
output-schema, and verbatim einsum checks. **MUST be called before finishing**
with at least one verification input (`main_program`, `main_program_path`,
`test_submit_script`, `test_submit_script_path`, `full_submit_script`, or
`full_submit_script_path`).

| Parameter | Type | Required / Default | Notes |
|---|---|---|---|
| `main_program` | `string` | optional | Inline Python source of `main.py` (preferred — avoids relative-path cwd issues). |
| `main_program_path` | `string` | optional | Path to `main.py` on disk (absolute, or relative to `workspace_root`). |
| `test_submit_script` | `string` | optional | Inline full contents of `submit.sh` / `submit_test.sh`. |
| `test_submit_script_path` | `string` | optional | Path to `submit.sh` / `submit_test.sh` on disk (absolute, or relative to `workspace_root`; do not pass alongside inline `test_submit_script`). |
| `full_submit_script` | `string` | optional | Inline full contents of `submit_full.sh`. |
| `full_submit_script_path` | `string` | optional | Path to `submit_full.sh` on disk (absolute, or relative to `workspace_root`; do not pass alongside inline `full_submit_script`). |
| `task_type` | `string` | optional | Enum: `"2pt_local"`, `"2pt_nonlocal"`, `"wilson_loop"`, `"3pt_meson"`, `"3pt_baryon"`, `"multi_hadron_2pt"`, `"analysis"`. **Omit `task_type` for `freeform` tasks!** |
| `ensemble_preset` | `string` | optional | Preset name (e.g., `"C24P29"`) for valence-mass, geometry, and MPI cross-checks. |
| `expected_einsum_substrings` | `array[string]` | optional | Exact einsum subscript strings from `generate_*` to verify verbatim in AST `contract()` calls. |
| `workspace_root` | `string` | optional (omitted) | Absolute workspace directory used to resolve relative `*_path` arguments. |
