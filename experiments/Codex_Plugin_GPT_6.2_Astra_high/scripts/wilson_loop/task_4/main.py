import sys

import numpy as np
from pyquda_utils import core, io
from pyquda_utils.core import X, Y, Z, T

resource_path = sys.argv[1]
cfg_num = sys.argv[2] if len(sys.argv) > 2 else "10000"
latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
R = 2
Tlen = 2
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
# The fourth group pads the gauge API. Only the first three enter the mean.
loops = gauge.loop([[path_xt], [path_yt], [path_zt], [path_xt]], [1.0, 1.0, 1.0, 0.0])

# Sum over local sites first, so each MPI rank contributes just one number.
local_sum = np.zeros(1, dtype=np.float64)
for plane in range(3):
    matrices = loops[plane].getHost().reshape(-1, Nc, Nc)
    local_sum[0] += np.trace(matrices, axis1=-2, axis2=-1).real.sum(dtype=np.float64)

global_sum = core.gatherLattice(local_sum, [-1, -1, -1, -1])
if core.getMPIRank() == 0:
    wilson_loop = global_sum.sum() / (3 * Nc * np.prod(latt_size))
    with open(f"wilson_loop_R{R}_T{Tlen}_cfg{cfg_num}.txt", "w") as output:
        output.write(f"{wilson_loop:.16e}\n")
