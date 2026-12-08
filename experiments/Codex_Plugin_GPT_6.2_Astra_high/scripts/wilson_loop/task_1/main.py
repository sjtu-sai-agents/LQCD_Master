"""Measure W(1,1) on one original C24P29 gauge configuration."""

import sys

from pyquda_utils import core, io


resource_path = sys.argv[1]
cfg_num = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
cfg_path = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    f"Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{cfg_num}.lime"
)

core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
gauge = io.readChromaQIOGauge(cfg_path)
gauge.toDevice()

# QUDA returns the total, spatial, and temporal plaquette averages.
# The temporal entry averages ReTr(U_loop)/3 over all sites and XT, YT, ZT.
wilson_loop = gauge.plaquette()[2]

if core.getMPIRank() == 0:
    with open(f"wilson_loop_R1_T1_cfg{cfg_num}.txt", "w") as output:
        output.write(f"{wilson_loop:.16e}\n")
