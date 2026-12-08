# Wilson Loops & Pure-Gauge Reference

## 1. Physics Formulas

### 1.1 Rectangular Wilson Loop
$$
W_{\mu\nu}(R,T) = \frac{1}{N_c} \mathrm{Re}\,\mathrm{Tr}\,\mathcal{P}\!\left[
\prod_{i=0}^{R-1} U_\mu(x + i\hat{\mu})
\prod_{j=0}^{T-1} U_\nu(x + R\hat{\mu} + j\hat{\nu})
\prod_{i=0}^{R-1} U_\mu^\dagger(x + T\hat{\nu} + (R-1-i)\hat{\mu})
\prod_{j=0}^{T-1} U_\nu^\dagger(x + (T-1-j)\hat{\nu})
\right]
$$

### 1.2 Static Quark–Antiquark Potential & Area Law
$$\langle W(R,T) \rangle \sim e^{-V(R)\,T} \quad (T \gg R), \qquad V(R) = V_0 + \frac{\alpha}{R} + \sigma R$$

- **Effective potential**: $V_\text{eff}(R, T) = \log \frac{\langle W(R, T) \rangle}{\langle W(R, T+1) \rangle} \xrightarrow{T\to\infty} V(R)$
- **Creutz ratio**: cancels the self-energy constant $V_0$ identically at large $T$:
  $$\chi(R, T) = -\log\frac{\langle W(R, T)\rangle \langle W(R-1, T-1)\rangle}{\langle W(R-1, T)\rangle \langle W(R, T-1)\rangle} \;\xrightarrow{T\to\infty}\; V(R) - V(R-1) = \sigma + \alpha\!\left(\frac{1}{R} - \frac{1}{R-1}\right)$$
  At finite $R$, the Coulomb piece $\alpha[1/R - 1/(R-1)] = -\alpha/[R(R-1)]$
  remains as an $O(1/R^2)$ correction; it vanishes asymptotically so
  $\chi(R, T) \to \sigma$ as $R, T \to \infty$.

### 1.3 Polyakov Loop (Deconfinement Order Parameter)
$$P(\vec{x}) = \frac{1}{N_c} \mathrm{Tr} \prod_{t=0}^{L_t - 1} U_4(\vec{x}, t)$$

---

## 2. `gauge.loop()` 4-Group Packing Table

`gauge.loop(groups, weights)` ALWAYS requires **4 groups** and **4 weights**:

| Active planes | `groups` | `weights` |
|---|---|---|
| 1 | `[[p1], [p1], [p1], [p1]]` | `[1.0, 0.0, 0.0, 0.0]` |
| 2 | `[[p1], [p2], [p1], [p2]]` | `[1.0, 1.0, 0.0, 0.0]` |
| 3 (`XT, YT, ZT`) | `[[p_xt], [p_yt], [p_zt], [p_xt]]` | `[1.0, 1.0, 1.0, 0.0]` |
| 4 | `[[p1], [p2], [p3], [p4]]` | `[1.0, 1.0, 1.0, 1.0]` |

---

## 3. Complete Flat Script: Single `W(R, T)` Averaged over XT, YT, ZT

```python
# Run: mpirun -np 4 python main.py <resource_path> <cfg_num>
import sys

import numpy as np
from pyquda_utils import core, io
from pyquda_utils.core import X, Y, Z, T as TDIR

# 1. Parameters (from mcp__lqcd_tools__get_ensemble_preset)
resource_path = sys.argv[1]
cfg_num = sys.argv[2]

latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
Nc = 3
R = 2
Tlen = 3

cfg_path_template = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    "Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{n_cfg}.lime"
)
out_path = f"wilson_loop_W_R{R}_T{Tlen}_cfg{cfg_num}.txt"

# 2. Initialize PyQUDA and load unsmeared gauge configuration
core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
cfg_path = cfg_path_template.format(n_cfg=cfg_num)
gauge = io.readChromaQIOGauge(cfg_path)
gauge.toDevice()
# Do NOT call gauge.stoutSmear(...) unless smearing is explicitly requested!

# 3. Compute XT, YT, ZT Wilson loops (4-group API rule)
path_XT = [X] * R + [TDIR] * Tlen + [-X] * R + [-TDIR] * Tlen
path_YT = [Y] * R + [TDIR] * Tlen + [-Y] * R + [-TDIR] * Tlen
path_ZT = [Z] * R + [TDIR] * Tlen + [-Z] * R + [-TDIR] * Tlen

res = gauge.loop([[path_XT], [path_YT], [path_ZT], [path_XT]], [1.0, 1.0, 1.0, 0.0])

# 4. Extract per-site ReTr, average planes, and MPI reduce with full 4D local_shape
grid = core.getGridSize()
local_shape = (
    2,
    latt_size[3] // grid[3],
    latt_size[2] // grid[2],
    latt_size[1] // grid[1],
    (latt_size[0] // grid[0]) // 2,
)
total_sites = latt_size[0] * latt_size[1] * latt_size[2] * latt_size[3]

re_tr_sum = None
for i in range(3):
    U = res[i].getHost().reshape(-1, Nc, Nc)
    re_tr = np.trace(U, axis1=-2, axis2=-1).real
    re_tr_sum = re_tr if re_tr_sum is None else (re_tr_sum + re_tr)

re_tr_avg = re_tr_sum / 3.0
global_sum = core.gatherLattice(re_tr_avg.reshape(local_shape), [-1, -1, -1, -1])

# 5. Save result on rank 0 (no header)
if core.getMPIRank() == 0:
    W_avg = float(global_sum.sum()) / float(total_sites * Nc)
    with open(out_path, "w") as f:
        f.write(f"{W_avg:.16e}\n")
```

---

## 4. Multi-`(R, T)` Loop Pattern (`R T value` or `R T w_xt w_yt w_zt w_avg`)

For scanning multiple `(R, Tlen)` pairs (e.g., `R = 1..4`, `Tlen = 1..4`):

```python
rows = []
for R in range(1, 5):
    for Tlen in range(1, 5):
        path_XT = [X] * R + [TDIR] * Tlen + [-X] * R + [-TDIR] * Tlen
        path_YT = [Y] * R + [TDIR] * Tlen + [-Y] * R + [-TDIR] * Tlen
        path_ZT = [Z] * R + [TDIR] * Tlen + [-Z] * R + [-TDIR] * Tlen

        res = gauge.loop([[path_XT], [path_YT], [path_ZT], [path_XT]], [1.0, 1.0, 1.0, 0.0])

        plane_vals = []
        for i in range(3):
            U = res[i].getHost().reshape(-1, Nc, Nc)
            re_tr = np.trace(U, axis1=-2, axis2=-1).real
            gathered = core.gatherLattice(re_tr.reshape(local_shape), [-1, -1, -1, -1])
            if core.getMPIRank() == 0:
                plane_vals.append(float(gathered.sum()) / float(total_sites * Nc))

        if core.getMPIRank() == 0:
            w_xt, w_yt, w_zt = plane_vals
            w_avg = (w_xt + w_yt + w_zt) / 3.0
            rows.append((R, Tlen, w_xt, w_yt, w_zt, w_avg))

if core.getMPIRank() == 0:
    with open(out_path, "w") as f:
        for R, Tlen, w_xt, w_yt, w_zt, w_avg in rows:
            # Match requested schema: either `R T w_avg` or `R T w_xt w_yt w_zt w_avg`
            f.write(f"{R} {Tlen} {w_avg:.16e}\n")
```

*(If optional HDF5 output is explicitly requested by the user, save under
`/wilson_loops` with dataset name `f"W_R{R}_T{Tlen}"` inside
`if core.getMPIRank() == 0:`.)*
