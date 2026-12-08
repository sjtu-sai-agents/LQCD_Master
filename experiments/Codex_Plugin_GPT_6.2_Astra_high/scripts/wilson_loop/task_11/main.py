"""Measure the C24P29 unsmeared W(4,1), averaged over XT, YT and ZT."""
import sys

import numpy as np
from pyquda_utils import core, io
from pyquda_utils.core import X, Y, Z, T

resource_path = sys.argv[1]
cfg_num = sys.argv[2] if len(sys.argv) > 2 else "10000"
latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
R = 4
Tlen = 1
Nc = 3

cfg_path = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    f"Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{cfg_num}.lime"
)
core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
gauge = io.readChromaQIOGauge(cfg_path)
gauge.toDevice()

path_xt = [X] * R + [T] * Tlen + [-X] * R + [-T] * Tlen
path_yt = [Y] * R + [T] * Tlen + [-Y] * R + [-T] * Tlen
path_zt = [Z] * R + [T] * Tlen + [-Z] * R + [-T] * Tlen
# The fourth group pads the four-direction interface.
loops = gauge.loop(
    [[path_xt], [path_yt], [path_zt], [path_xt]], [1.0, 1.0, 1.0, 0.0]
)

grid = core.getGridSize()
local_shape = (
    2,
    latt_size[3] // grid[3],
    latt_size[2] // grid[2],
    latt_size[1] // grid[1],
    latt_size[0] // grid[0] // 2,
)
trace_sum = np.zeros(local_shape, dtype=np.float64)
for plane in range(3):
    matrices = loops[plane].getHost()
    trace_sum += np.trace(matrices, axis1=-2, axis2=-1).real.reshape(local_shape)

# Sum locally first so MPI communicates only one number per rank.
local_sum = np.array([trace_sum.sum()])
global_sum = core.gatherLattice(local_sum, [-1, -1, -1, -1])
if core.getMPIRank() == 0:
    wilson_loop = global_sum.sum() / (3 * Nc * np.prod(latt_size))
    with open(f"wilson_loop_R{R}_T{Tlen}_cfg{cfg_num}.txt", "w") as output:
        output.write(f"{wilson_loop:.16e}\n")
