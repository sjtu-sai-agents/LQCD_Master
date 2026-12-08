import sys

import numpy as np
from pyquda_utils import core, io
from pyquda_utils.core import X, Y, Z, T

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

path_xt = [X, T, T, -X, -T, -T]
path_yt = [Y, T, T, -Y, -T, -T]
path_zt = [Z, T, T, -Z, -T, -T]
# The fourth group pads the gauge.loop call. Only the first three enter W.
loops = gauge.loop([[path_xt], [path_yt], [path_zt], [path_xt]], [1.0, 1.0, 1.0, 0.0])

grid = core.getGridSize()
local_shape = (
    2,
    latt_size[3] // grid[3],
    latt_size[2] // grid[2],
    latt_size[1] // grid[1],
    (latt_size[0] // grid[0]) // 2,
)
local_trace = np.zeros(local_shape, dtype=np.float64)
for plane in range(3):
    matrices = loops[plane].getHost().reshape(*local_shape, Nc, Nc)
    local_trace += np.trace(matrices, axis1=-2, axis2=-1).real

trace_sum = core.gatherLattice(local_trace, [-1, -1, -1, -1])
if core.getMPIRank() == 0:
    wilson_loop = trace_sum.sum() / (3 * Nc * np.prod(latt_size))
    with open(f"wilson_loop_R1_T2_cfg{cfg_num}.txt", "w") as output:
        output.write(f"{wilson_loop:.16e}\n")
