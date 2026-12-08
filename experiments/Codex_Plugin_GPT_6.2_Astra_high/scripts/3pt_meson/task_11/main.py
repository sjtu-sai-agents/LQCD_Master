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

latt_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 4]
source_position = [0, 0, 0, 0]
tseq = 8
m_l, m_s = -0.2770, -0.2356
tol_l, tol_s = 1.0e-10, 1.0e-10
maxiter = 10000
xi_0 = 1.0
csw = 1.160920226
multigrid = [[6, 6, 6, 3], [4, 4, 4, 6]]
cfg_path = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    f"Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_{cfg_num}.lime"
)

core.init(grid_size, latt_size, backend="cupy", resource_path=resource_path)
latt_info = core.LatticeInfo(latt_size, t_boundary=-1, anisotropy=1.0)
gauge_raw = io.readChromaQIOGauge(cfg_path)
gauge_raw.toDevice()
gauge_stout = gauge_raw.copy()
del gauge_raw
gauge_stout.stoutSmear(1, 0.125, 4)

dirac_s = core.getDirac(latt_info, m_s, tol_s, maxiter, xi_0, csw, csw, multigrid)
dirac_l = core.getDirac(latt_info, m_l, tol_l, maxiter, xi_0, csw, csw, multigrid)
pt_src = source.source12(latt_info, "point", source_position)
with dirac_s.useGauge(gauge_stout):
    prop_s = core.invertPropagator(dirac_s, pt_src)
with dirac_l.useGauge(gauge_stout):
    prop_l = core.invertPropagator(dirac_l, pt_src)
del pt_src

# ═══════════════════════════════════════════════════════
# Meson 3pt (ONE-DAGGER sequential source): bar(u) gamma5 s -> bar(u) gamma5 d
#   Current: bar(d) gamma_x s, absolute global sink timeslice t_sink = tseq
#   Connected topologies: 1 (antiquark_spectator)
#   CRITICAL: Meson 3pt (antiquark-spectator) uses ONE dagger (on prop_seq ONLY — NO dagger on sink block B!).
# ═══════════════════════════════════════════════════════

G5 = cp.asarray(gamma.gamma(15), dtype=cp.complex128)
Gamma_snk = cp.asarray(gamma.gamma(15), dtype=cp.complex128)  # gamma5
Gamma_src = cp.asarray(gamma.gamma(15), dtype=cp.complex128)  # gamma5
Gamma_cur = cp.asarray(gamma.gamma(1), dtype=cp.complex128)  # gamma_x

# --- Topology 1: antiquark spectator (u -> prop_l), sequential (d -> dirac_l), forward (s -> prop_s) ---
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
with dirac_l.useGauge(gauge_stout):
    prop_seq = core.invertPropagator(dirac_l, src_seq)

# Step 3: Single G5-dagger on prop_seq and current contraction
prop_seq_dag = core.LatticePropagator(latt_info)
prop_seq_dag.data = contract(
    "AB, wtzyxCBab, CD -> wtzyxADba",
    G5, prop_seq.data.conj(), G5,
)
three_pt_local = contract(
    "wtzyxABba, BC, wtzyxCAab -> t",
    prop_seq_dag.data, Gamma_cur, prop_s.data,
)

# Step 4: MPI gather (convert CuPy -> NumPy with .get() first!)
C3_t = core.gatherLattice(three_pt_local.get(), [0, -1, -1, -1])

if core.getMPIRank() == 0:
    corr = np.asarray(C3_t).reshape(latt_size[3])
    t = np.arange(latt_size[3])
    rows = np.column_stack((t, corr.real, corr.imag))
    np.savetxt(f"Kminus_piminus_Vx_tseq8_cfg{cfg_num}.txt", rows,
               fmt=["%d", "%.16e", "%.16e"])

del prop_l, prop_s, B, src_seq, prop_seq, prop_seq_dag
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
