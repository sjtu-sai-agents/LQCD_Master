import sys

import numpy as np
from pyquda_utils import core, io
from pyquda_utils.core import X, Y, Z, T

resource_path = sys.argv[1]
cfg_num = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
cfg_path = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    f"Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{cfg_num}.lime"
)
R = 3
Tlen = 1
Nc = 3

core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
gauge = io.readChromaQIOGauge(cfg_path)
gauge.toDevice()

paths = [
    [mu] * R + [T] * Tlen + [-mu] * R + [-T] * Tlen
    for mu in (X, Y, Z)
]
# The fourth group pads the four-direction loop interface.
loops = gauge.loop(
    [[paths[0]], [paths[1]], [paths[2]], [paths[0]]],
    [1.0, 1.0, 1.0, 0.0],
)

# Sum over both checkerboard parities and every local site before MPI reduction.
local_sum = np.zeros(1, dtype=np.float64)
for plane in range(len(paths)):
    links = loops[plane].getHost()
    local_sum[0] += np.trace(links, axis1=-2, axis2=-1).real.sum(dtype=np.float64)

global_sum = core.gatherLattice(local_sum, [-1, -1, -1, -1])
if core.getMPIRank() == 0:
    wilson_loop = global_sum.sum() / (len(paths) * Nc * np.prod(latt_size))
    with open(f"wilson_loop_R{R}_T{Tlen}_cfg{cfg_num}.txt", "w") as output:
        output.write(f"{wilson_loop:.16e}\n")
