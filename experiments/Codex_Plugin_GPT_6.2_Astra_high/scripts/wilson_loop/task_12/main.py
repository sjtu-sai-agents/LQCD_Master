import sys

import numpy as np
from pyquda_utils import core, io
from pyquda_utils.core import X, Y, Z, T as TDIR

resource_path = sys.argv[1]
cfg_num = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
Nc = 3
cfg_path = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    f"Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{cfg_num}.lime"
)

core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
gauge = io.readChromaQIOGauge(cfg_path)
gauge.toDevice()
grid = core.getGridSize()
local_shape = (
    2,
    latt_size[3] // grid[3],
    latt_size[2] // grid[2],
    latt_size[1] // grid[1],
    (latt_size[0] // grid[0]) // 2,
)
volume = np.prod(latt_size)

rows = []
for R in range(1, 5):
    for Tlen in range(1, 5):
        path_xt, path_yt, path_zt = [
            [mu] * R + [TDIR] * Tlen + [-mu] * R + [-TDIR] * Tlen
            for mu in (X, Y, Z)
        ]
        # The fourth path fills the unused slot in the gauge.loop API.
        loops = gauge.loop(
            [[path_xt], [path_yt], [path_zt], [path_xt]],
            [1.0, 1.0, 1.0, 0.0],
        )
        trace_sum = np.zeros(local_shape, dtype=np.float64)
        for plane in range(3):
            links = loops[plane].getHost()
            trace_sum += np.trace(links, axis1=-2, axis2=-1).real.reshape(local_shape)
        global_sum = core.gatherLattice(trace_sum, [-1, -1, -1, -1])
        if core.getMPIRank() == 0:
            value = global_sum.sum() / (3 * Nc * volume)
            rows.append((R, Tlen, value))

if core.getMPIRank() == 0:
    with open(f"wilson_loops_cfg{cfg_num}.txt", "w", encoding="ascii") as output:
        for R, Tlen, value in rows:
            output.write(f"{R} {Tlen} {value:.16e}\n")
