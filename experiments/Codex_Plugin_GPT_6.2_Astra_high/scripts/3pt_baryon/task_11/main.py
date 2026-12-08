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
csw = 1.160920226
xi_0 = 1.0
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
gauge_stout.stoutSmear(1, 0.125, 4)
del gauge_raw

pt_src = source.source12(latt_info, "point", source_position)
dirac_l = core.getDirac(latt_info, m_l, tol_l, maxiter, xi_0, csw, csw, multigrid)
with dirac_l.useGauge(gauge_stout):
    prop_l = core.invertPropagator(dirac_l, pt_src)
dirac_s = core.getDirac(latt_info, m_s, tol_s, maxiter, xi_0, csw, csw, multigrid)
with dirac_s.useGauge(gauge_stout):
    prop_s = core.invertPropagator(dirac_s, pt_src)
del pt_src, dirac_s

# (d,s,s) -> (u,d,s) with unit spatial phases at sink and insertion.
I4 = cp.eye(4, dtype=cp.complex128)
G5 = cp.asarray(gamma.gamma(15), dtype=cp.complex128)
Gt = cp.asarray(gamma.gamma(8), dtype=cp.complex128)
Gamma_cur = cp.asarray(gamma.gamma(1), dtype=cp.complex128)  # gamma_x
Tmat = 0.5 * (I4 + Gt)  # P_plus
Cg5 = cp.asarray(gamma.gamma(5), dtype=cp.complex128)  # = C @ G5

# Epsilon tensor (GPU)
eps = cp.zeros((3, 3, 3), dtype=cp.complex128)
eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0

# Step 1: Sink block B (sum over 2 connected Wick topologies)
B = core.LatticePropagator(latt_info)
# Each term is local in position. Process one local time slice at a time
# to bound the GPU memory used by spin-color intermediates.
for t_local in range(latt_info.Lt):
    sl = slice(t_local, t_local + 1)
    strange_slice = prop_s.data[:, sl]
    light_slice = prop_l.data[:, sl]
    B.data[:, sl] = (
        - contract("JB,ibc,KF,jef,GH,wtzyxHGfc,wtzyxFBeb->wtzyxJKij", Cg5, eps, Cg5, eps, Tmat, strange_slice, light_slice)  # topo 0
        + contract("AB,abi,KF,jef,JH,wtzyxHAfa,wtzyxFBeb->wtzyxJKij", Cg5, eps, Cg5, eps, Tmat, strange_slice, light_slice)  # topo 1
    )
del strange_slice, light_slice, prop_l

# Step 2: First G5-dagger on sink block B
B.data = contract(
    "AB, wtzyxCBji, CD -> wtzyxADij",
    G5, B.data.conj(), G5,
)

# Step 3: Sequential source and inversion
src_seq = source.sequential12(B, tseq)
del B
cp.get_default_memory_pool().free_all_blocks()
with dirac_l.useGauge(gauge_stout):
    prop_seq = core.invertPropagator(dirac_l, src_seq)

del src_seq

# Step 4: Second G5-dagger on sequential propagator
prop_seq_dag = core.LatticePropagator(latt_info)
prop_seq_dag.data = contract(
    "AB, wtzyxCBji, CD -> wtzyxADij",
    G5, prop_seq.data.conj(), G5,
)

# Step 5: Current insertion trace Tr[ prop_seq_dag @ Gamma_cur @ prop_s ]
three_pt_local = contract(
    "wtzyxijba, jk, wtzyxkiab -> t",
    prop_seq_dag.data, Gamma_cur, prop_s.data,
)

# Step 6: MPI gather (convert CuPy -> NumPy with .get() first!)
C3_t = core.gatherLattice(three_pt_local.get(), [0, -1, -1, -1])

if core.getMPIRank() == 0:
    correlator = np.asarray(C3_t).reshape(latt_size[3])
    t = np.arange(latt_size[3])
    np.savetxt(
        f"xi_minus_lambda_vx_tseq8_cfg{cfg_num}.txt",
        np.column_stack((t, correlator.real, correlator.imag)),
        fmt=["%d", "%.16e", "%.16e"],
    )

del prop_seq, prop_seq_dag, prop_s
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
