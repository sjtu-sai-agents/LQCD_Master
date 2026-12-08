# Run: mpirun -n 4 python3 main.py ~/.cache 10000
import gc
import os
import sys

import cupy as cp
import numpy as np
from opt_einsum import contract
from pyquda_utils import core, gamma, io, source

resource_path = os.path.expanduser(sys.argv[1])
cfg_num = int(sys.argv[2]) if len(sys.argv) > 2 else 10000

# C24P29 lattice and Wilson-clover valence parameters.
latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
t_boundary = -1
anisotropy = 1.0
xi_0 = 1.0
csw = 1.160920226
multigrid = [[6, 6, 6, 3], [4, 4, 4, 6]]
maxiter = 10000
m_l, m_b, m_c = -0.2770, 1.5, 0.4159
tol_l, tol_b, tol_c = 1e-10, 1e-14, 1e-14
source_position = [0, 0, 0, 0]
tseq = 8
cfg_path = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    f"Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{cfg_num}.lime"
)

core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
latt_info = core.LatticeInfo(latt_size, t_boundary=t_boundary, anisotropy=anisotropy)
gauge_raw = io.readChromaQIOGauge(cfg_path)
gauge_raw.toDevice()
gauge_stout = gauge_raw.copy()
gauge_stout.stoutSmear(1, 0.125, 4)
del gauge_raw

pt_src = source.source12(latt_info, "point", source_position)
dirac_l = core.getDirac(latt_info, m_l, tol_l, maxiter, xi_0, csw, csw, multigrid)
with dirac_l.useGauge(gauge_stout):
    prop_l = core.invertPropagator(dirac_l, pt_src)
del dirac_l

dirac_b = core.getDirac(latt_info, m_b, tol_b, maxiter, xi_0, csw, csw, multigrid)
with dirac_b.useGauge(gauge_stout):
    prop_b = core.invertPropagator(dirac_b, pt_src)
del dirac_b, pt_src

dirac_c = core.getDirac(latt_info, m_c, tol_c, maxiter, xi_0, csw, csw, multigrid)
# Both spatial Fourier phases are unity at zero momentum.
# ═══════════════════════════════════════════════════════
# Meson 3pt (ONE-DAGGER sequential source): bar(u) gamma5 b -> bar(u) gamma5 c
#   Current: bar(c) gamma_x b, absolute global sink timeslice t_sink = tseq
#   Connected topologies: 1 (antiquark_spectator)
#   CRITICAL: Meson 3pt (antiquark-spectator) uses ONE dagger (on prop_seq ONLY — NO dagger on sink block B!).
# ═══════════════════════════════════════════════════════

G5 = cp.asarray(gamma.gamma(15), dtype=cp.complex128)
Gamma_snk = cp.asarray(gamma.gamma(15), dtype=cp.complex128)  # gamma5
Gamma_src = cp.asarray(gamma.gamma(15), dtype=cp.complex128)  # gamma5
Gamma_cur = cp.asarray(gamma.gamma(1), dtype=cp.complex128)  # gamma_x

# --- Topology 1: antiquark spectator (u -> prop_l), sequential (c -> dirac_c), forward (b -> prop_b) ---
Gamma_snk_bar = G5 @ Gamma_snk.conj().T @ G5
Gamma_src_bar = G5 @ Gamma_src.conj().T @ G5

# Step 1: Sink block B = Gamma_snk_bar @ prop_l @ Gamma_src_bar (NO dagger on B!)
B = core.LatticePropagator(latt_info)
B.data = contract(
    "AB, wtzyxBCba, CD -> wtzyxADba",
    Gamma_snk_bar, prop_l.data, Gamma_src_bar,
)

# Step 2: Sequential source and inversion
src_seq = source.sequential12(B, tseq)
del B, prop_l
with dirac_c.useGauge(gauge_stout):
    prop_seq = core.invertPropagator(dirac_c, src_seq)

del src_seq, dirac_c

# Step 3: Single G5-dagger on prop_seq and current contraction
prop_seq_dag = core.LatticePropagator(latt_info)
prop_seq_dag.data = contract(
    "AB, wtzyxCBab, CD -> wtzyxADba",
    G5, prop_seq.data.conj(), G5,
)
three_pt_local = contract(
    "wtzyxABba, BC, wtzyxCAab -> t",
    prop_seq_dag.data, Gamma_cur, prop_b.data,
)

# Step 4: MPI gather (convert CuPy -> NumPy with .get() first!)
C3_t = core.gatherLattice(three_pt_local.get(), [0, -1, -1, -1])

if core.getMPIRank() == 0:
    t = np.arange(latt_size[3])
    rows = np.column_stack((t, C3_t.real, C3_t.imag))
    np.savetxt(f"Bminus_D0_Vx_tseq8_cfg{cfg_num}.txt", rows, fmt=["%d", "%.16e", "%.16e"])

del prop_seq_dag, prop_seq, prop_b, gauge_stout
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
