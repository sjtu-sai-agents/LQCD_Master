---
name: pyquda-gauge
description: >
  Physics reasoning and flat PyQUDA code generation for pure-gauge Lattice QCD
  observables computed directly from gauge links: rectangular Wilson loops
  W(R,T), static quark-antiquark potential, Creutz ratios, Polyakov loops,
  topological charge, and Wilson flow. Involves NO quark propagators, NO Dirac
  operators, and NO fermion inversions. Covers exact 4-group gauge.loop() API,
  4D MPI local_shape reduction via core.gatherLattice, strict smearing
  fidelity, standardized .txt output formats, and verification via
  mcp__lqcd_tools__verify_lqcd_script. Trigger on: Wilson loop, Polyakov loop,
  topological charge, static potential, pure-gauge observable, gauge-only
  computation, or Wilson flow.
---

# PyQUDA Pure-Gauge Observables

## Purpose

Generate a flat, self-contained PyQUDA **data production script** (`main.py`)
that reads a gauge configuration and computes pure-gauge observables (Wilson
loops, Polyakov loops, topological charge, etc.) directly from the SU(3) gauge
links.

- **Pure gauge only**: Do NOT construct Dirac operators, sources, quark
  propagators, or fermion inversions.
- **No analysis code**: Write per-configuration raw measurements to disk; leave
  ensemble averaging and static-potential fitting to `lqcd-analysis`.
- **Deliverable filenames & rank-0 I/O**: Write `main.py` (and `submit.sh` or
  `submit_test.sh`/`submit_full.sh` via `mcp__lqcd_tools__render_slurm_script`).
  Guard ALL output file writes with `if core.getMPIRank() == 0:`; non-root ranks
  must never create or overwrite `.txt` files.
- **Flat single-file style**: Hardcode parameters at the top (fetched via
  `mcp__lqcd_tools__get_ensemble_preset`), accept only
  `resource_path = sys.argv[1]` and `cfg_num = sys.argv[2]`, and avoid `main()`,
  helper functions, classes, `argparse`, `logging`, or `try/except`.

See `references/wilson_loop.md` for complete worked examples and equations.

---

## Physics Summary

### Rectangular Wilson Loop $W_{\mu\nu}(R, T)$

$$
W_{\mu\nu}(R,T) = \frac{1}{N_c} \mathrm{Re}\,\mathrm{Tr}\,\mathcal{P}\!\left[
\prod_{i=0}^{R-1} U_\mu(x + i\hat{\mu})
\prod_{j=0}^{T-1} U_\nu(x + R\hat{\mu} + j\hat{\nu})
\prod_{i=0}^{R-1} U_\mu^\dagger(x + T\hat{\nu} + (R-1-i)\hat{\mu})
\prod_{j=0}^{T-1} U_\nu^\dagger(x + (T-1-j)\hat{\nu})
\right]
$$

Path: forward $\mu$ ($R$ steps) $\to$ forward $\nu$ ($T$ steps) $\to$ backward
$\mu$ ($R$ steps) $\to$ backward $\nu$ ($T$ steps).
Spatial-temporal planes (`XT`, `YT`, `ZT`) are averaged equally to improve
statistics for the static quark–antiquark potential
$V(R) = -\lim_{T\to\infty}\frac{1}{T}\log\langle W(R,T)\rangle = V_0 + \alpha/R + \sigma R$.

---

## PyQUDA Conventions & Critical Rules

### 1. Imports & Direction Constants
```python
# Run: mpirun -np 4 python main.py <resource_path> <cfg_num>
import os
import sys

import numpy as np
from pyquda_utils import core, io
from pyquda_utils.core import X, Y, Z, T as TDIR
```
*(Alias `T as TDIR` or name the loop temporal extent `Tlen` so an integer
variable `T` never shadows the direction constant `T`!)*

- Direction constants: `X`, `Y`, `Z`, `T` (forward) and `-X`, `-Y`, `-Z`, `-T`
  (backward).
- Field data layout: `LatticeGauge` is `[4, 2, Lt, Lz, Ly, Lx//2, Nc, Nc]`;
  each element `res[i]` from `gauge.loop()` is a `LatticeLink` of shape
  `[2, Lt, Lz, Ly, Lx//2, Nc, Nc]`.

### 2. Strict Link-Smearing Fidelity
- **DO NOT apply `stoutSmear` or any link smearing unless explicitly requested!**
  Many pure-gauge Wilson-loop tasks explicitly require measuring on the
  **original unsmeared gauge links**.
- Only call `gauge.stoutSmear(n_step, rho, n_dim)` when the task specifies
  stout link smearing.

### 3. Exact 4-Group `gauge.loop()` Rule (CRITICAL)

`gauge.loop(groups, weights)` **REQUIRES exactly 4 outer groups and 4 weights**
(passing 1, 2, or 3 groups crashes with `IndexError`). Pad unused slots with a
dummy path and weight `0.0`:

```python
path_XT = [X] * R + [TDIR] * Tlen + [-X] * R + [-TDIR] * Tlen
path_YT = [Y] * R + [TDIR] * Tlen + [-Y] * R + [-TDIR] * Tlen
path_ZT = [Z] * R + [TDIR] * Tlen + [-Z] * R + [-TDIR] * Tlen

# Exactly 4 groups and 4 weights; 4th entry is zero-weight API padding
res = gauge.loop([[path_XT], [path_YT], [path_ZT], [path_XT]], [1.0, 1.0, 1.0, 0.0])
```

### 4. Trace Extraction & 4D MPI Reduction (CRITICAL)

Each `res[i]` is a GPU matrix field, NOT a scalar. Transfer to CPU with
`.getHost()`, compute the per-site real trace, reshape to the **exact 4D
partitioned local shape** (dividing ALL 4 lattice dimensions by `grid`), and
reduce with `core.gatherLattice(..., [-1, -1, -1, -1])`:

```python
Nc = 3
grid = core.getGridSize()
local_shape = (
    2,
    latt_size[3] // grid[3],
    latt_size[2] // grid[2],
    latt_size[1] // grid[1],
    (latt_size[0] // grid[0]) // 2,
)
total_sites = latt_size[0] * latt_size[1] * latt_size[2] * latt_size[3]

re_tr_planes = []
for i in range(3):
    U = res[i].getHost().reshape(-1, Nc, Nc)
    re_tr_planes.append(np.trace(U, axis1=-2, axis2=-1).real)

# Average equally over XT, YT, ZT (or reduce each plane separately if per-plane output is needed)
re_tr_avg = (re_tr_planes[0] + re_tr_planes[1] + re_tr_planes[2]) / 3.0
global_sum = core.gatherLattice(re_tr_avg.reshape(local_shape), [-1, -1, -1, -1])

if core.getMPIRank() == 0:
    W_avg = float(global_sum.sum()) / float(total_sites * Nc)
```

> **CRITICAL CHECKS**:
> - Divide **ALL 4 dimensions** (`latt_size[3]//grid[3]`, `latt_size[2]//grid[2]`,
>   `latt_size[1]//grid[1]`, `(latt_size[0]//grid[0])//2`) so the script works
>   for any 4D `process_grid` (e.g., `F32P30` `[1,1,2,4]` or `H48P32` `[1,2,2,6]`).
> - Always guard rank-0 processing and file writing with `if core.getMPIRank() == 0:`
>   (`gatherLattice` returns `None` on non-root ranks).
> - Never use `core.allreduce()` (does not exist) or raw `mpi4py` when
>   `core.gatherLattice` handles PyQUDA's communicator directly.

### 5. Standardized `.txt` Output Formats (Rank 0 Only)

Write `.txt` output directly into the run directory (`./<name>.txt`) with
`%.16e` precision and **no header or extra text** when requested:

- **Single `(R, T)` observable** (e.g., `W(R=1, T=1)`):
  ```python
  if core.getMPIRank() == 0:
      with open(out_path, "w") as f:
          f.write(f"{W_avg:.16e}\n")
  ```
- **Multi-`(R, T)` averaged scan** (`R T value` per line, no header):
  ```python
  if core.getMPIRank() == 0:
      with open(out_path, "w") as f:
          for R, Tlen, W_avg in rows:
              f.write(f"{R} {Tlen} {W_avg:.16e}\n")
  ```
- **Full per-plane table** (when per-plane XT/YT/ZT values are requested):
  `R T w_xt w_yt w_zt w_avg` (6 columns, `%.16e`).
- **HDF5 output** (only if explicitly requested by the user): dataset key
  `f"W_R{R}_T{Tlen}"` under `/wilson_loops` (guard with `if core.getMPIRank() == 0:`).

---

## Other Pure-Gauge Observables

- **Polyakov loop**: $P(\vec{x}) = \frac{1}{N_c}\mathrm{Tr}\prod_{t=0}^{L_t-1} U_4(\vec{x}, t)$.
  Use `gauge.polyakov()` if provided by your PyQUDA build. For a manual fallback
  on a **time-distributed MPI grid** (e.g., `grid_size = [1, 1, 1, 4]` where
  each rank owns only a local segment $L_t^\text{loc} = L_t / G_t$):
  1. On each rank, multiply the local temporal links at each spatial site into
     an $N_c \times N_c$ segment matrix $P_\text{seg}(\vec{x}) = \prod_{t=0}^{L_t^\text{loc}-1} U_4(\vec{x}, t)$
     (**NEVER** trace each rank's segment before combining across temporal ranks!).
  2. Gather or reduce the $N_c \times N_c$ segment matrices in temporal rank
     order ($r_t = 0, 1, \dots, G_t - 1$) and multiply them sequentially at each
     spatial site $\vec{x}$ to form the full closed temporal product.
  3. Only AFTER multiplying across all $G_t$ temporal ranks, take
     $\frac{1}{N_c}\mathrm{Tr}$ and average over spatial volume $L_x L_y L_z$.
- **Topological charge**: Clover-leaf field strength $F_{\mu\nu}$ from plaquettes, $Q = \frac{1}{32\pi^2}\sum_x \epsilon_{\mu\nu\rho\sigma}\mathrm{Tr}[F_{\mu\nu}F_{\rho\sigma}]$.
- **Wilson flow**: Iterative link smearing flow measuring action density $E(t)$ and $Q(t)$ per flow time.

---

## Mandatory Post-Write Verification

Always call `mcp__lqcd_tools__verify_lqcd_script` with `task_type="wilson_loop"`
and `ensemble_preset=...` (plus any Slurm scripts from
`mcp__lqcd_tools__render_slurm_script`) and fix every reported error.

---

## Common Issues

| Problem | Fix |
|---|---|
| `IndexError` in `gauge.loop()` | Pass **exactly 4** outer path groups and 4 weights (pad dummies with weight `0.0`). |
| `ValueError` in `.reshape(local_shape)` | Divide ALL 4 dims by `grid`: `(2, Lt//grid[3], Lz//grid[2], Ly//grid[1], (Lx//grid[0])//2)`. |
| `TypeError` shadowing `T` direction | Import `T as TDIR` or name loop temporal length `Tlen`, never `T`. |
| Wrong value from unrequested smearing | Never call `stoutSmear` on raw Wilson loop tasks unless explicitly asked. |
| Missing `1/Nc` or `1/V` normalization | Divide `float(global_sum.sum())` by `float(total_sites * Nc)`. |
| Non-root `AttributeError: 'NoneType'` | Always wrap `global_sum.sum()` and file I/O inside `if core.getMPIRank() == 0:`. |
