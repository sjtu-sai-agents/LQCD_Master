# LQCD Master

<div align="center">

**Codex-Native Lattice QCD Plugin — Deterministic Wick Contractions, PyQUDA Code Generation & Static Verification**

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![OpenAI Codex Plugin](https://img.shields.io/badge/Codex-Plugin%20v1.0-1E3A8A.svg)](plugins/lqcd-master/.codex-plugin/plugin.json)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

LQCD Master is a self-contained **OpenAI Codex plugin** that turns natural-language Lattice QCD physics specifications into verified, cluster-ready PyQUDA scripts and MPI-reconciled Slurm submission files.

Rather than wrapping an LLM inside a custom standalone Planner/Executor loop, **Codex itself serves as the agentic engine**, equipped with:

- **6 progressive-disclosure domain skills** (`lqcd-master:*`) covering workflow routing, hadron correlator theory, spectral analysis, PyQUDA coding standards, pure-gauge Wilson loops, and statistical fitting.
- **9 deterministic, read-only MCP tools** (`mcp__lqcd_tools__*`) over pure-stdlib stdio JSON-RPC for Wick contraction / `opt_einsum` codegen, ensemble preset lookup, MPI-reconciled Slurm script rendering, deep AST + domain static verification, and LIME gauge header probing.
- **1 lightweight `PostToolUse` hook** that automatically runs `lqcd_tools.static_check` whenever Codex writes or edits a PyQUDA `.py` or Slurm `.sh` script and feeds any errors straight back into Codex's context.

---

## Architecture

```text
Natural-language LQCD physics request
                 │
                 ▼
       ┌───────────────────┐
       │   OpenAI Codex    │  Native agentic reasoning, planning & editing
       └─────────┬─────────┘
                 │
     ┌───────────┼──────────────────────────────┐
     ▼           ▼                              ▼
 6 Skills    9 MCP Tools (`lqcd_tools`)    PostToolUse Hook
 (physics,   • generate_{meson,baryon}_    • Fast-path <20ms exit
  PyQUDA,      {2pt,3pt} & multi_hadron    • Auto-verifies edited
  gauge,     • get_ensemble_preset           PyQUDA .py / Slurm .sh
  analysis)  • render_slurm_script         • Surfaces static errors
             • verify_lqcd_script            immediately to Codex
             • probe_gauge_header
                 │
                 ▼
   Verified flat `main.py` + `submit_test.sh` / `submit_full.sh`
```

---

## Quick Start (Codex Installation)

### Install from a local clone

```bash
git clone https://github.com/sjtu-sai-agents/LQCD_Master.git
codex plugin marketplace add /path/to/LQCD_Master
codex plugin add lqcd-master@lqcd-master-marketplace
```

### Install directly from GitHub

```bash
codex plugin marketplace add sjtu-sai-agents/LQCD_Master
codex plugin add lqcd-master@lqcd-master-marketplace
```

> **Note for plugin developers:** `codex plugin add` copies `plugins/lqcd-master/` into `$CODEX_HOME/plugins/cache/`. After editing files under `plugins/lqcd-master/`, refresh the cached installation:
>
> ```bash
> codex plugin remove lqcd-master@lqcd-master-marketplace
> codex plugin add lqcd-master@lqcd-master-marketplace
> ```

### Optional local Python CLI installation

```bash
pip install -e ".[dev]"
lqcd-tools --help
```

Minimal runtime dependencies: `numpy>=1.24`, `pyyaml>=6.0`, `opt_einsum>=3.3` (no `openai`, `prompt_toolkit`, or external `mcp` SDK required). Bundled YAML presets and cluster defaults are packaged inside `lqcd_tools/data/` so installed wheels work cleanly outside the repository checkout.

---

## Bundled Codex Skills (`lqcd-master:*`)

| Skill | Role |
| --- | --- |
| `lqcd-master:lqcd-workflow` | Primary end-to-end router: classify task → load ensemble preset → generate contractions via MCP → write flat `main.py` → render Slurm scripts → verify before finishing. |
| `lqcd-master:lqcd-physics-correlator` | Interpolating operators, DeGrand–Rossi gamma bitmask conventions (`gamma(4)=γ_z`, never `gamma(3)`), connected-only default, Fermi-statistics diquark rules (`Cg1` vs `Cg5`), and meson (antiquark- vs quark-spectator 1-dagger) vs baryon (2-dagger) sequential sources. |
| `lqcd-master:lqcd-physics-spectrum` | Spectral decomposition and fit templates (periodic meson `cosh`, anti-periodic baryon opposite-parity backward state, 3pt relativistic factorization). |
| `lqcd-master:pyquda-tool` | Flat single-file PyQUDA script rules, exact imports, valence-mass & flavor-tolerance rules, CuPy/MPI safety (`.get()`, `latt_info.Lt`, `covDev` context scoping), GPU memory streaming, and standardized `.txt` output schemas. |
| `lqcd-master:pyquda-gauge` | Pure-gauge calculations, 4-group `gauge.loop()` Wilson loop conventions, local rank shape reshaping, and plaquette/loop averaging. |
| `lqcd-master:lqcd-analysis` | Statistical resampling (bootstrap/jackknife), time-reflection-safe folding, multi-state `lsqfit`, 3pt ratio/summation/simultaneous fits, and fit diagnostics. |

---

## Bundled MCP Tools (`mcp__lqcd_tools__*`)

All 9 tools are exposed by `plugins/lqcd-master/mcp/server.py` (configured in `plugins/lqcd-master/.mcp.json`) with read-only MCP annotations (`readOnlyHint: true`, `destructiveHint: false`, `idempotentHint: true`, `openWorldHint: false`) for seamless non-interactive execution in `codex exec`:

| MCP Tool | Purpose |
| --- | --- |
| `generate_meson_2pt` | Connected meson 2pt local/nonlocal contractions with strict gamma alias validation, positive correlator convention (`-Tr[S_a† (γ_5 Γ_snk) S_q (Γ_src^D γ_5)]`), vector polarization averaging (`[gamma(1), gamma(2), gamma(4)]`), and composite gammas (`g1g5`–`g4g5`, `gtg5`). |
| `generate_baryon_2pt` | Baryon 2pt Wick contraction & `opt_einsum` codegen supporting `P_plus`/`P_minus`/`I4`, `c_gamma`, asymmetric diquark gammas (`C@Gx` vs `Gx@C`), and Fermi-statistics zero-vanishing guards for identical-flavor `Cg5` diquarks. |
| `generate_meson_3pt` | Meson 3pt sequential-source codegen (`tseq` = absolute global sink timeslice) using the exact ONE-dagger convention (`Gamma_bar = G5 @ Gamma.conj().T @ G5`, no dagger on sink block `B`), handling both antiquark-spectator and quark-spectator topologies. |
| `generate_baryon_3pt` | Baryon 3pt sequential-source codegen (`tseq` = absolute global sink timeslice) using the TWO-dagger convention with verified DeGrand–Rossi bitmasks, `P_plus`/`P_minus`, `Cg1`/`Cg5`, and vector/axial currents. |
| `generate_multi_hadron_2pt` | Self-contained multi-hadron 2pt sink/contraction codegen returned directly as a string (no global `cwd` write race). |
| `get_ensemble_preset` | Returns exact valence quark masses under `quark_mass` (`quark_mass.light`, `quark_mass.strange`, `quark_mass.charm`, and optional `quark_mass.bottom` where configured — e.g., `C24P29` includes `bottom`, whereas `F32P30`–`F32P21` omit it), `clover`, `xi_0`, `multigrid`, `dimensions`, `process_grid`, `mpi_num`, and per-flavor solver tolerances (`light`/`strange`: `1e-10`, `charm`/`bottom`: `1e-14`), preventing sea-mass typos from `.lime` filenames. |
| `render_slurm_script` | Deterministically renders `submit_test.sh` / `submit_full.sh` and reconciles `nodes * ntasks_per_node == mpi_num == prod(process_grid)`. |
| `verify_lqcd_script` | Deep AST + domain static checker (inspects function/class bodies, bans `pyquda_plugins.pycontract`, catches `gamma.gamma(3)` bitmask mistakes, raw CuPy passed to `gatherLattice`, `latt_size[3]` vs `latt_info.Lt`, `inv_param.true_res` array truthiness, valence/sea mass mismatches, meson 3pt double-dagger bugs, Slurm MPI mismatches, and `bash -n` syntax). |
| `probe_gauge_header` | Reads LIME binary gauge headers to inspect container format (`ildg` / `chroma_qio`), lattice geometry `[Lx, Ly, Lz, Lt]`, and record previews. |

---

## Cluster & Ensemble Configuration

`lqcd_tools` ships 7 CLQCD ensemble presets in [`plugins/lqcd-master/lqcd_tools/data/ensemble_presets.yaml`](plugins/lqcd-master/lqcd_tools/data/ensemble_presets.yaml) (`C24P29`, `F32P30`, `G36P29`, `H48P32`, `C48P14`, `C32P23`, `F32P21`) and a default Slurm template in [`plugins/lqcd-master/lqcd_tools/data/default_cluster.yaml`](plugins/lqcd-master/lqcd_tools/data/default_cluster.yaml).

To override cluster or ensemble settings for your own HPC site without modifying the installed plugin cache, set either environment variable (both are forwarded via `.mcp.json` `env_vars`) or place a project-local / user-level override file:

- **Cluster config precedence:** explicit `cluster_config_path` parameter → `$LQCD_CLUSTER_CONFIG` → `<workspace>/.lqcd-master.yaml` → `~/.config/lqcd-master/cluster.yaml` → bundled `lqcd_tools/data/default_cluster.yaml`.
- **Ensemble presets precedence:** explicit `presets_path` parameter → `$LQCD_ENSEMBLE_PRESETS` → `<workspace>/.lqcd-ensembles.yaml` → bundled `lqcd_tools/data/ensemble_presets.yaml`.

> **Tip (relative paths in MCP calls):** The bundled MCP server runs with `"cwd": "."` rooted at the cached plugin directory. When calling `get_ensemble_preset`, `render_slurm_script`, `verify_lqcd_script`, or `probe_gauge_header` with user files or project-local `.lqcd-master.yaml` / `.lqcd-ensembles.yaml` overrides, pass absolute paths (or an explicit `workspace_root` where supported).

Example `get_ensemble_preset(preset="C24P29")` response access:

```python
masses = preset["quark_mass"]
m_l = masses["light"]       # -0.2770
m_s = masses["strange"]     # -0.2356 (valence — NOT sea -0.2400 from .lime filename!)
m_c = masses["charm"]       #  0.4159
m_b = masses.get("bottom")  #  1.5 on C24P29; None on ensembles without bottom (e.g. F32P30)
```

> **Valence vs. sea mass safeguard:** Gauge filenames often embed sea quark masses (e.g., `ms-0.2400` on `C24P29`) that differ from the tuned valence quark masses (`m_s = -0.2356`). Always query `get_ensemble_preset` instead of parsing masses from `.lime` filenames.

---

## Repository Structure

```text
.
├── .agents/
│   └── plugins/
│       └── marketplace.json                # Codex plugin marketplace catalog
├── plugins/
│   └── lqcd-master/                        # Self-contained Codex plugin root (zero symlinks)
│       ├── .codex-plugin/
│       │   └── plugin.json                 # Codex plugin manifest
│       ├── .mcp.json                       # Bundled `lqcd_tools` stdio MCP server config
│       ├── assets/
│       │   └── icon.svg                    # Plugin icon
│       ├── hooks/
│       │   ├── hooks.json                  # PostToolUse hook definition
│       │   └── post_edit_verify.py         # Fast-path static verification hook
│       ├── lqcd_tools/                     # Pure-Python contraction, preset, Slurm & checker package
│       │   └── data/
│       │       ├── default_cluster.yaml    # Default Slurm/module template (packaged in wheel)
│       │       └── ensemble_presets.yaml   # 7 CLQCD ensemble presets (packaged in wheel)
│       ├── mcp/
│       │   └── server.py                   # Pure-stdlib JSON-RPC 2.0 stdio MCP server
│       └── skills/                         # 6 Codex domain skills (SKILL.md + agents/openai.yaml)
├── tests/                                  # Unit tests for lqcd_tools, MCP server, hooks & eval harness
├── eval/                                   # CPU PyQUDA emulator, grader & isolated Codex benchmark runner
├── benchmark/                              # 70 C24P29 validation tasks + standard-method references
├── experiments/                            # Historical experiment runs and per-model summaries
├── LICENSE                                 # MIT License
└── pyproject.toml                          # Python packaging & pytest configuration
```

---

## Local Testing & Evaluation Workflow

### 1. Run unit and calibration tests

```bash
pip install -e ".[dev]"
pytest
```

This verifies **77 automated tests**:
- **`tests/test_lqcd_tools.py` (42 tests):** All 256 DeGrand–Rossi gamma identities, all 5 contraction generators (syntax-compiled and numerically cross-checked against independent dense/Wick oracles), Slurm MPI reconciliation, `verify_lqcd_script`, `probe_gauge_header`, `PostToolUse` hook path extraction, packaged YAML resource loading (`importlib.resources` + isolated wheel verification), and full stdio JSON-RPC MCP round-trips.
- **`tests/test_eval_harness.py` (35 tests):** Calibration of the deterministic 4-rank `6^3 x 72` 4-leaf Clover PyQUDA/CuPy CPU emulator (`eval/mock_pyquda/`) against all 5 official `benchmark/*/standard/benchmark.py` scripts, historical passing/sign-flip/failing experiment scripts, anti-loophole grader checks, and isolated runner provenance.

To verify an installed wheel outside the repository checkout:

```bash
uv build --wheel --out-dir /tmp/lqcd-dist .
python3 -m venv /tmp/lqcd-venv && /tmp/lqcd-venv/bin/pip install --no-deps /tmp/lqcd-dist/lqcd_master-*.whl
(cd /tmp && PYTHONPATH="" /tmp/lqcd-venv/bin/lqcd-tools preset C24P29)
```

### 2. Run and grade the isolated 70-task Codex benchmark

The evaluation harness stages a plugin-only marketplace and runs `codex exec` inside an isolated `CODEX_HOME` and empty `HOME` (with `apps = false`, `memories = false`, `remote_plugin = false`, and only `lqcd-master@lqcd-master-marketplace` installed) so zero user skills or external plugins leak into benchmark measurements:

```bash
# Run and grade a subset or the full 70-task benchmark (pass --model to select any Codex model)
python3 eval/run_benchmark.py --model gpt-5.4 --categories 2pt_local 2pt_nonlocal wilson_loop 3pt_meson 3pt_baryon

# Re-grade an existing benchmark run directory without re-invoking Codex
python3 eval/run_benchmark.py --grade-only --output-dir <existing-run-dir>

# Grade a single generated script directly against its deterministic mock reference
python3 eval/grade_benchmark.py grade-script --category 2pt_local --task-id 1 --script /path/to/main.py
```

---

## Benchmark Results (70-Task C24P29 Suite)

The [`benchmark/`](benchmark/) suite defines **70 independent validation tasks** on the C24P29 ensemble (`cfg 10000`, point source, zero momentum): **2pt local (20)**, **2pt nonlocal (10)**, **Wilson loop (12)**, **3pt meson (13)**, and **3pt baryon (15)**.

| System | Backbone | Eval Backend | Exact | Sign Flip / Mismatch | Failure | Exact Accuracy |
| --- | --- | --- | :---: | :---: | :---: | :---: |
| **[Codex Plugin GPT-6.2 Astra (high)](experiments/Codex_Plugin_GPT_6.2_Astra_high/summary.md)** *(v1.0)* | `gpt-6.2-astra` (`high`) | Calibrated 4-rank CPU emulator¹ | **70** | 0 | 0 | **100.0%** |
| [LQCD Master (Legacy)](experiments/LQCD_Master_GPT_5.4/summary.md) | GPT-5.4 | SJTU DCU cluster | **63** | 3 | 4 | **90.0%** |
| [LQCD Master (Legacy)](experiments/LQCD_Master_DeepSeek/summary.md) | DeepSeek V4 Pro | SJTU DCU cluster | **56** | 2 | 12 | **80.0%** |
| [Claude Code Baseline](experiments/Claude_Code_GPT_5.4/) *(20-task subset, 4 runs)* | GPT-5.4 + PyQUDA Wiki | SJTU DCU cluster | **0 / 20** | 0 | 20 | **0.0%** |

**Codex Plugin (`gpt-6.2-astra`, `high`) key metrics:** **70/70 Exact** (`100.0%` Exact Acc., `100.0%` Sign-Equiv Acc., `70/70` `machine_exact=True` across `2pt_local` 20/20, `2pt_nonlocal` 10/10, `wilson_loop` 12/12, `3pt_meson` 13/13, `3pt_baryon` 15/15), worst `max_rel_err = 3.200e-12`, worst `max_abs_err = 5.551e-15`, avg `90.8s/task` (`22m 34s` wall at `--concurrency 5`), `278/280` MCP calls succeeded (`99.3%`, 2 self-recovered intermediate `verify_lqcd_script` checks), `web_search_count = 0`, and `0` repository leakage hits.

> ¹ **Evaluation Methodology Note:** The Codex Plugin run was executed **strictly offline** via isolated `codex exec` (`gpt-6.2-astra`, `model_reasoning_effort="high"`, `web_search="disabled"`, plugin-only staged marketplace, isolated `CODEX_HOME`, and fresh empty per-attempt `HOME` and working directories outside the repository; `0` repository-reference hits across pre-archive JSONL event-log scans; kernel-enforced read confinement under same-user execution requires a separate OS user, container, or VM per [`eval/run_benchmark.py`](eval/run_benchmark.py)) and cross-validated side-by-side against all 5 unmodified official `benchmark/*/standard/benchmark.py` scripts on our calibrated 4-rank `6^3 x 72` 4-leaf Clover PyQUDA/CuPy CPU emulator (whereas the upstream GPT-5.4, DeepSeek V4 Pro, and Claude Code baselines were evaluated on the SJTU DCU cluster). All 70 generated `main.py` and `submit.sh` deliverables are archived verbatim under [`experiments/Codex_Plugin_GPT_6.2_Astra_high/scripts/`](experiments/Codex_Plugin_GPT_6.2_Astra_high/scripts/) for direct SJTU DCU cluster verification.  
> **Exact:** matches the standard-method reference across all required rows within `|Δ| <= max(1e-12, 1e-7 * ref_peak) + 1e-3 * |ref|` (see [`eval/grade_benchmark.py`](eval/grade_benchmark.py)); all 70 archived Codex Plugin tasks also passed the tighter `machine_exact` check (worst `max_rel_err = 3.200e-12`). Headline **Exact Accuracy** is `Exact / 70`.  
> **Sign Flip:** global $\gamma_5$-Hermiticity sign convention (`-1 × ref`) on hadronic correlators only (never permitted on pure-gauge Wilson loops); reported separately.  
> **Failure:** code-generation, API, physics-convention, schema, or execution errors.

---

## Contributing

1. Add or update ensemble/cluster definitions via `$LQCD_CLUSTER_CONFIG` / `$LQCD_ENSEMBLE_PRESETS` or under `plugins/lqcd-master/lqcd_tools/data/`.
2. Keep `plugins/lqcd-master/` completely self-contained with **zero symlinks** (Codex skips symlinks when copying plugins into its cache).
3. Run `pytest` and refresh your local Codex plugin cache before opening a pull request.

## License

MIT — see [LICENSE](LICENSE) for details.
