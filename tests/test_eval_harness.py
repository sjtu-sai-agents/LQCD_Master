"""Comprehensive verification, anti-loophole, and historical calibration suite for eval/.

Proves that eval/mock_pyquda/ + eval/grade_benchmark.py + eval/run_benchmark.py are
physically faithful, strictly honest (zero rubber-stamping loopholes), properly
isolated, and accurately reproduce real SJTU cluster PASS / SIGN_FLIP / FAILURE
outcomes across GPT-5.4, DeepSeek, and Claude Code historical benchmark scripts.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.grade_benchmark import (  # noqa: E402
    CATEGORIES,
    DEFAULT_CACHE_DIR,
    DEFAULT_MASS_SHIFT,
    DEFAULT_REF_DIR,
    MOCK_PYQUDA_DIR,
    TASKS_CATALOG,
    _validate_execution_audit,
    build_task_catalog,
    compare_output_against_reference,
    generate_mock_references,
    get_task_spec,
    grade_task,
    pin_category_generation,
    resolve_numpy_python,
    resolve_reference_file,
    run_script_emulated,
    static_check_script,
    validate_category_manifest,
    validate_slurm_script,
    write_summary_report,
)
from eval.run_benchmark import (  # noqa: E402
    _codex_home_is_clean_and_verified,
    _compute_generation_fingerprint,
    _compute_grading_fingerprint,
    _derive_report_attribution,
    build_codex_exec_command,
    build_sanitized_codex_env,
    build_task_prompt,
    compute_plugin_tree_sha256,
    merge_no_proxy,
    parse_codex_jsonl,
    render_isolated_config_toml,
    resolve_codex_endpoint_settings,
    run_and_grade_single_task,
    select_tasks,
    setup_isolated_codex_home,
    stage_plugin_only_marketplace,
)

EXP_ROOT = REPO_ROOT / "experiments"
C24P29_CFG10000 = (
    "/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    "Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_10000.lime"
)


def _run_mock_py(code: str, extra_env: dict | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(MOCK_PYQUDA_DIR)
    env["MOCK_PYQUDA_VIRTUAL_LIME"] = "1"
    env["MOCK_PYQUDA_SOLVE_CACHE_DIR"] = str(DEFAULT_CACHE_DIR)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [resolve_numpy_python(), "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. Core Mock PyQUDA API, CuPy, opt_einsum & Physics Invariant Tests
# ---------------------------------------------------------------------------

def test_gamma_algebra_polarize_and_directions():
    res = _run_mock_py(
        """
import numpy as np
from pyquda_utils import gamma
from pyquda_utils.core import X, Y, Z, T

I4 = gamma.gamma(0)
G1, G2, G3, G4, G5 = gamma.gamma(1), gamma.gamma(2), gamma.gamma(4), gamma.gamma(8), gamma.gamma(15)
assert np.allclose(G1 @ G2 @ G3 @ G4, G5)
assert np.allclose(G5, np.diag([1, 1, -1, -1]))
assert np.allclose(gamma.gamma(14), G1 @ G5)
for g in (G1, G2, G3, G4, G5):
    assert np.allclose(g, g.conj().T)
    assert np.allclose(g @ g, I4)
C = G2 @ G4
assert np.allclose((C @ G5).T, -(C @ G5))
assert np.allclose((C @ G1).T, +(C @ G1))

# Every supported polarize() index must be a Hermitian idempotent rank-2 projector
for idx in (0, 1, 2, 3):
    P = gamma.polarize(idx)
    assert np.allclose(P, P.conj().T, atol=1e-15), f"polarize({idx}) not Hermitian"
    assert np.allclose(P @ P, P, atol=1e-15), f"polarize({idx}) not idempotent"
    assert np.linalg.matrix_rank(P) == 2, f"polarize({idx}) rank != 2"
try:
    gamma.polarize(4)
    raise AssertionError("unsupported polarize index must fail")
except ValueError:
    pass

assert int(X) == 0 and int(Y) == 1 and int(Z) == 2 and int(T) == 3
assert int(-X) == 4 and int(-Y) == 5 and int(-Z) == 6 and int(-T) == 7
assert int(-(-X)) == 0
"""
    )
    assert res.returncode == 0, res.stderr


def test_strict_api_traps_cupy_opt_einsum_and_unified_gauge():
    res = _run_mock_py(
        f"""
import numpy as np
import cupy as cp
import opt_einsum as oe
from pyquda import init, isQUDAInitialized, isGridInitialized, isDeviceInitialized
from pyquda.field import LatticeInfo, LatticeGauge, LatticePropagator
from pyquda_comm import array
from pyquda_utils import core, io

# 1. pycontract circular import
try:
    from pyquda_plugins import pycontract
    raise AssertionError("pycontract import should fail")
except ImportError as exc:
    assert "circular import" in str(exc)

# 2. CuPy fidelity: shape constructor, copy isolation, GPU ufunc dispatch, implicit host rejection, RNG
buf = cp.ndarray((2, 3), dtype=cp.complex128)
assert buf.shape == (2, 3) and buf.dtype == np.complex128
host_arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
dev_arr = cp.asarray(host_arr)
host_arr[0] = -999.0
assert dev_arr.get()[0] == 1.0  # copy isolation

# Real CuPy supports GPU ufunc/array-function dispatch returning CuPy arrays
s_dev = np.sum(dev_arr)
assert isinstance(s_dev, cp.ndarray) and float(s_dev.get()) == 6.0
f_dev = np.isfinite(dev_arr)
assert isinstance(f_dev, cp.ndarray) and bool(np.all(f_dev).get())

# Implicit host conversion (np.asarray) & mixed host+device (including operators & where=) all fail
for fn in (
    lambda: np.asarray(dev_arr),
    lambda: np.add(host_arr, dev_arr),
    lambda: dev_arr + host_arr,
    lambda: host_arr + dev_arr,
    lambda: dev_arr @ host_arr,
    lambda: cp.matmul(dev_arr, host_arr),
    lambda: cp.dot(dev_arr, host_arr),
    lambda: cp.einsum("i,i->", dev_arr, host_arr),
    lambda: np.add(dev_arr, dev_arr, where=np.array([True, False, True])),
):
    try:
        fn()
        raise AssertionError("Implicit host transfer / mixed host+device must fail")
    except TypeError as exc:
        assert "Implicit conversion" in str(exc)

# List-valued NumPy dispatch wraps returned arrays as cp.ndarray (P1 #16)
split_parts = np.split(cp.asarray([1.0, 2.0, 3.0, 4.0]), 2)
assert isinstance(split_parts, list) and all(isinstance(p, cp.ndarray) for p in split_parts)

rng = cp.random.default_rng(123)
assert isinstance(rng.normal(size=(4,)), cp.ndarray)

# 3. opt_einsum dp optimizer, labels >= 52, shapes=True, constants, >6 ops + memory_limit (P1 #17)
a, b, c = cp.ones((2, 3)), cp.ones((3, 4)), cp.ones((4, 5))
dp_res = oe.contract("ij,jk,kl->il", a, b, c, optimize="dp")
assert isinstance(dp_res, cp.ndarray) and np.allclose(dp_res.get(), 12.0)
int52_res = oe.contract(a, [52, 53], b, [53, 54], c, [54, 55], [52, 55], optimize="dp")
assert isinstance(int52_res, cp.ndarray) and np.allclose(int52_res.get(), 12.0)
path, info = oe.contract_path("ij,jk,kl->il", (2, 3), (3, 4), (4, 5), shapes=True, optimize="dp")
assert len(path) == 2
expr = oe.contract_expression("ij,jk,kl->il", a, (3, 4), (4, 5), constants=[0], optimize="dp")
assert np.allclose(expr(b, c).get(), 12.0)
chain7 = [np.ones((2, 2)) for _ in range(7)]
p7, _ = oe.contract_path("ab,bc,cd,de,ef,fg,gh->ah", *chain7, optimize="dp", memory_limit=16)
assert len(p7) == 6
assert np.allclose(oe.contract("ab,bc,cd,de,ef,fg,gh->ah", *chain7, optimize="dp", memory_limit=16), 64.0)

# 4. arrayAsNumpy requires backend=
try:
    array.arrayAsNumpy(dev_arr)
    raise AssertionError("arrayAsNumpy without backend must fail")
except TypeError:
    pass
assert isinstance(array.arrayAsNumpy(dev_arr, backend="cupy"), np.ndarray)

# 5. init_quda=False honored & MPI grid mismatch check
init([1, 1, 1, 1], [4, 4, 4, 8], init_quda=False)
assert isGridInitialized() and isDeviceInitialized() and not isQUDAInitialized()
try:
    core.init([1, 1, 1, 4], [24, 24, 24, 72], backend="cupy")
    raise AssertionError("Grid/MPI mismatch must fail when MOCK_PYQUDA_SIZE=1")
except ValueError as exc:
    assert "must matches MPI size" in str(exc)

# 6. Unified canonical gauge field + public gauge.data mutation sync + APE/HYP + context locks
core.init([1, 1, 1, 1], [4, 4, 4, 8], backend="cupy")
assert isQUDAInitialized()
li = LatticeInfo([4, 4, 4, 8], t_boundary=-1)
g = LatticeGauge(li)
assert g.lexico(force_numpy=True).shape == (4, 8, 4, 4, 4, 3, 3)

# Identity loopTrace == complex(3 * V, 0)
lt_id = g.loopTrace([[core.X, core.T, -core.X, -core.T]])
assert lt_id.dtype == np.complex128 and np.isclose(lt_id[0], 3.0 * (4 * 4 * 4 * 8))

# Mutate public g.data with nontrivial SU(3) field -> loop(), plaquette(), loopTrace() all agree!
import _physics as Pmod
U_rand = Pmod.generate_su3_gauge_lexico((4, 4, 4, 8), seed=42)
g.data = Pmod.eo_from_lexico(U_rand, tzyx_start=1)
assert np.isclose(g.plaquette()[0], Pmod.compute_plaquette(U_rand)[0], atol=1e-14)
W_manual = Pmod.compute_wilson_loop_lexico(U_rand, [0, 3, 4, 7])
assert np.isclose(g.loopTrace([[core.X, core.T, -core.X, -core.T]])[0], np.sum(np.trace(W_manual, axis1=-2, axis2=-1)), atol=1e-12)

# Verify stout vs APE vs HYP distinctness + HYP alpha2/alpha3 sensitivity + in-place isolation
g_stout = g.copy(); g_stout.stoutSmear(1, 0.125, 4)
g_ape = g.copy(); g_ape.apeSmear(1, 0.5, 4)
g_hyp1 = g.copy(); g_hyp1.hypSmear(1, 0.75, 0.6, 0.3, 4)
g_hyp2 = g.copy(); g_hyp2.hypSmear(1, 0.75, 0.2, 0.3, 4)
g_hyp3 = g.copy(); g_hyp3.hypSmear(1, 0.75, 0.6, 0.1, 4)
assert np.isclose(g.plaquette()[0], Pmod.compute_plaquette(U_rand)[0], atol=1e-15)
assert g_stout.plaquette()[0] > g.plaquette()[0] + 0.1
assert not np.allclose(g_stout.getHost(), g_ape.getHost())
assert not np.allclose(g_hyp1.getHost(), g_hyp2.getHost())
assert not np.allclose(g_hyp1.getHost(), g_hyp3.getHost())

# Verify gauge.loop enforces 4 groups & gatherLattice rejects CuPy & context locks
try:
    g.loop([[[core.X, core.T, -core.X, -core.T]]], [1.0])
    raise AssertionError("gauge.loop with 1 group must fail")
except IndexError:
    pass
try:
    core.gatherLattice(dev_arr, [0, -1, -1, -1])
    raise AssertionError("gatherLattice must reject CuPy array")
except TypeError:
    pass

# Verify getWilson positional 5th arg multigrid (P1 #12) & getClover strict signature
w_dirac = core.getWilson(li, 0.1, 1e-10, 1000, [[2, 2, 2, 2]])
assert w_dirac.multigrid == [[2, 2, 2, 2]] and w_dirac.clover_coeff_t == 0.0
d = core.getClover(li, -0.2770, 1e-10, 1000, 1.0, clover_csw_t=1.160920226, clover_csw_r=1.160920226)
assert d.clover_coeff_t == 1.160920226 and d.clover_coeff_r == 1.160920226
try:
    core.getClover(li, -0.2770, 1e-10, 1000, nonexistent_kw=1.0)
    raise AssertionError("getClover must reject unknown kwargs")
except TypeError:
    pass

with g.use():
    try:
        core.gatherLattice(np.zeros(4), [0, -1, -1, -1])
        raise AssertionError("gatherLattice inside gauge.use() must fail")
    except RuntimeError:
        pass
    try:
        with d.useGauge(g_stout):
            pass
        raise AssertionError("nested useGauge inside gauge.use() must fail")
    except RuntimeError:
        pass
"""
    )
    assert res.returncode == 0, res.stderr


def test_unreduced_dirac_physics_phases_io_and_mpi_collectives():
    """Verify exact unshifted 4-leaf Clover physics, APE/HYP gauge covariance, tiny RHS, cache validation,
    phases/colorvector, I/O precedence, odd-Lx rejection, and multi-rank sync/gaussianSmear/IPC cleanup."""
    res = _run_mock_py(
        """
import os
import tempfile
from pathlib import Path
import numpy as np
import cupy as cp
import _physics as Pmod
from pyquda.field import LatticeInfo, LatticeGauge, LatticePropagator
from pyquda_utils import core, io, gamma, source
from pyquda_utils.phase import MomentumPhase, GridPhase

core.init([1, 1, 1, 1], [4, 4, 4, 8], backend="cupy")
li = LatticeInfo([4, 4, 4, 8], t_boundary=-1, anisotropy=1.0)
assert li._emu_global_size == [4, 4, 4, 8]  # ZERO spatial reduction!

# Pure operator fidelity (default mass_shift=0.0): periodic identity links, mass=0.1 -> exact 10.0!
U_id = np.broadcast_to(np.eye(3, dtype=np.complex128), (4, 8, 4, 4, 4, 3, 3)).copy()
src_const = np.zeros((8, 4, 4, 4, 4, 4, 3, 3), dtype=np.complex128)
src_const[..., 0, 0, 0, 0] = 1.0
p_id, r_id, _ = Pmod.solve_clover_dirac(U_id, src_const, mass=0.1, tol=1e-12, maxiter=500, t_boundary=1)
assert abs(p_id[0, 0, 0, 0, 0, 0, 0, 0] - 10.0) < 1e-11 and r_id[0] < 1e-11

# Tiny RHS scale invariance (1e-165 & 1e-151), maxiter=0, unconverged not cached, corrupt NPZ rejected (P1 #9, #10)
with tempfile.TemporaryDirectory() as ctmp:
    cdir = Path(ctmp) / "cache"
    p_tiny, r_tiny, _ = Pmod.solve_clover_dirac(U_id, src_const * 1e-165, mass=0.1, tol=1e-12, maxiter=500, t_boundary=1)
    assert abs(p_tiny[0, 0, 0, 0, 0, 0, 0, 0] / 1e-165 - 10.0) < 1e-10 and r_tiny[0] < 1e-11
    p_151, r_151, _ = Pmod.solve_clover_dirac(U_id, src_const * 1e-151, mass=0.1, tol=1e-12, maxiter=500, t_boundary=1)
    assert abs(p_151[0, 0, 0, 0, 0, 0, 0, 0] / 1e-151 - 10.0) < 1e-10
    p0, r0, it0 = Pmod.solve_clover_dirac(U_id, src_const, mass=0.1, tol=1e-12, maxiter=0, t_boundary=1, cache_dir=cdir)
    assert it0 == 0 and r0[0] == 1.0 and not list(cdir.glob("*.npz"))
    U_rand = Pmod.generate_su3_gauge_lexico((4, 4, 4, 8), seed=99)
    p1_unconv, r1_unconv, it1 = Pmod.solve_clover_dirac(U_rand, src_const, mass=0.1, tol=1e-12, maxiter=1, t_boundary=-1, cache_dir=cdir)
    assert it1 == 1 and r1_unconv[0] > 1e-3 and not list(cdir.glob("*.npz"))
    # Strict requested tolerance check (no 10x slack): maxiter=1 at tol=0.05 with residual > 0.05 MUST NOT cache!
    _, r1_lo, it1_lo = Pmod.solve_clover_dirac(U_rand, src_const, mass=0.1, tol=0.05, maxiter=1, t_boundary=-1, cache_dir=cdir)
    assert it1_lo == 1 and r1_lo[0] > 0.05 and not list(cdir.glob("*.npz"))
    # Plant corrupt 1-element NPZ and string-bool converged=["False"] NPZ cache hits -> both MUST be rejected!
    key_id = Pmod._hash_solve_key(U_id, 0.1, 1e-12, 500, 1.0, 0.0, 0.0, 1, 1.0, src_const, mass_shift=0.0)
    cdir.mkdir(exist_ok=True)
    np.savez(cdir / f"solve_{key_id}.npz", prop=np.zeros(1), true_res=np.zeros(1), iters=np.array([0]), converged=np.array([True]))
    p_clean, _, _ = Pmod.solve_clover_dirac(U_id, src_const, mass=0.1, tol=1e-12, maxiter=500, t_boundary=1, cache_ro_dir=cdir)
    assert p_clean.shape == src_const.shape and abs(p_clean[0, 0, 0, 0, 0, 0, 0, 0] - 10.0) < 1e-11
    np.savez(
        cdir / f"solve_{key_id}.npz",
        prop=np.full_like(p_clean, 999.0),
        true_res=np.zeros((12,), dtype=np.float64),
        iters=np.array([1], dtype=np.int64),
        converged=np.array(["False"]),
    )
    p_clean2, _, _ = Pmod.solve_clover_dirac(U_id, src_const, mass=0.1, tol=1e-12, maxiter=500, t_boundary=1, cache_ro_dir=cdir)
    assert abs(p_clean2[0, 0, 0, 0, 0, 0, 0, 0] - 10.0) < 1e-11

# Exact SU(3) gauge covariance for stout, APE, and HYP smearing (< 1e-13) (P0 #6)
rng_g = np.random.default_rng(77)
G = Pmod.project_su3(rng_g.normal(size=(8, 4, 4, 4, 3, 3)) + 1j * rng_g.normal(size=(8, 4, 4, 4, 3, 3)))
G_dag = np.swapaxes(G.conj(), -1, -2)
def _gtrans(u_in):
    out = np.empty_like(u_in)
    for mu in range(4):
        out[mu] = G @ u_in[mu] @ Pmod._shift_lexico(G_dag, 1, mu)
    return out
for sname, sfn in (
    ("stout", lambda u: Pmod.stout_smear_lexico(u, 1, 0.125, 4)),
    ("ape", lambda u: Pmod.ape_smear_lexico(u, 1, 0.5, 4)),
    ("hyp", lambda u: Pmod.hyp_smear_lexico(u, 1, 0.75, 0.6, 0.3, 4)),
):
    cov_err = np.max(np.abs(sfn(_gtrans(U_rand)) - _gtrans(sfn(U_rand))))
    assert cov_err < 1e-13, f"{sname} gauge covariance error {cov_err}"

# Diagonal SU(3) singular/phase-cut counterexample (2^4, diag(a,b,a*b), seed 11): APE & HYP < 1e-13!
rng_d = np.random.default_rng(11)
a_s = rng_d.choice([-1.0, 1.0], size=(4, 2, 2, 2, 2))
b_s = rng_d.choice([-1.0, 1.0], size=(4, 2, 2, 2, 2))
U_diag = np.zeros((4, 2, 2, 2, 2, 3, 3), dtype=np.complex128)
U_diag[..., 0, 0] = a_s; U_diag[..., 1, 1] = b_s; U_diag[..., 2, 2] = a_s * b_s
G2 = Pmod.project_su3(rng_d.normal(size=(2, 2, 2, 2, 3, 3)) + 1j * rng_d.normal(size=(2, 2, 2, 2, 3, 3)))
G2_dag = np.swapaxes(G2.conj(), -1, -2)
def _gtrans2(u_in):
    out = np.empty_like(u_in)
    for mu in range(4):
        out[mu] = G2 @ u_in[mu] @ Pmod._shift_lexico(G2_dag, 1, mu)
    return out
assert np.max(np.abs(Pmod.ape_smear_lexico(_gtrans2(U_diag), 1, 0.5, 4) - _gtrans2(Pmod.ape_smear_lexico(U_diag, 1, 0.5, 4)))) < 1e-13
assert np.max(np.abs(Pmod.hyp_smear_lexico(_gtrans2(U_diag), 1, 0.75, 0.6, 0.3, 4) - _gtrans2(Pmod.hyp_smear_lexico(U_diag, 1, 0.75, 0.6, 0.3, 4)))) < 1e-13

g = LatticeGauge(li, _u_lexico=U_rand)
g.toDevice()
g.stoutSmear(1, 0.125, 4)

d_val = core.getClover(li, 0.10, 1e-12, 10000, 1.0, clover_csw_t=1.160920226, clover_csw_r=1.160920226)
d_sea = core.getClover(li, 0.15, 1e-12, 10000, 1.0, clover_csw_t=1.160920226, clover_csw_r=1.160920226)

src1 = source.source12(li, "point", [0, 0, 0, 0])
src2 = source.source12(li, "point", [1, 0, 0, 2])
src_lin = LatticePropagator(li)
src_lin.data = 0.7 * src1.data - 0.3j * src2.data

with d_val.useGauge(g):
    p1 = core.invertPropagator(d_val, src1)
    p2 = core.invertPropagator(d_val, src2)
    p_lin = core.invertPropagator(d_val, src_lin)

# 12-element true_res array & linearity
assert isinstance(d_val.invert_param.true_res, np.ndarray) and d_val.invert_param.true_res.shape == (12,)
assert np.all(d_val.invert_param.true_res < 1e-11)
assert np.max(np.abs(p_lin.getHost() - (0.7 * p1.getHost() - 0.3j * p2.getHost()))) < 1e-10

# Mass & anisotropy sensitivity
with d_sea.useGauge(g):
    p_sea = core.invertPropagator(d_sea, src1)
assert np.linalg.norm(p1.getHost() - p_sea.getHost()) / np.linalg.norm(p1.getHost()) > 1e-3

li_aniso = LatticeInfo([4, 4, 4, 8], t_boundary=-1, anisotropy=1.4)
d_aniso = core.getClover(li_aniso, 0.10, 1e-12, 10000, 1.0, clover_csw_t=1.160920226, clover_csw_r=1.160920226)
g_aniso = LatticeGauge(li_aniso, _u_lexico=g._get_canonical_u_lexico())
g_aniso.toDevice()
with d_aniso.useGauge(g_aniso):
    p_aniso = core.invertPropagator(d_aniso, source.source12(li_aniso, "point", [0, 0, 0, 0]))
assert np.linalg.norm(p1.getHost() - p_aniso.getHost()) / np.linalg.norm(p1.getHost()) > 1e-2

# gamma.gamma() returns CuPy array + exact on-diagonal & off-diagonal gamma5-Hermiticity
G5_dev = gamma.gamma(15)
assert isinstance(G5_dev, cp.ndarray)
G5 = G5_dev.get()
p1_lex = p1.lexico(force_numpy=True)
p2_lex = p2.lexico(force_numpy=True)
s00 = p1_lex[0, 0, 0, 0]
assert np.max(np.abs(np.einsum("ab,cbji,cd->adij", G5, s00.conj(), G5) - s00)) < 1e-10
s_x1_x0 = p1_lex[2, 0, 0, 1]
s_x0_x1 = p2_lex[0, 0, 0, 0]
assert np.max(np.abs(np.einsum("ab,cbji,cd->adij", G5, s_x1_x0.conj(), G5) - s_x0_x1)) < 1e-10

# float.hex() cache key separates adjacent IEEE floats & different mass_shifts
k1 = Pmod._hash_solve_key(U_rand, 1.0, 1e-12, 100, 1.0, 1.0, 1.0, -1, 1.0, src1.lexico(force_numpy=True), mass_shift=0.0)
k2 = Pmod._hash_solve_key(U_rand, float(np.nextafter(1.0, 2.0)), 1e-12, 100, 1.0, 1.0, 1.0, -1, 1.0, src1.lexico(force_numpy=True), mass_shift=0.0)
k3 = Pmod._hash_solve_key(U_rand, 1.0, 1e-12, 100, 1.0, 1.0, 1.0, -1, 1.0, src1.lexico(force_numpy=True), mass_shift=0.35)
assert k1 != k2 and k1 != k3

# MomentumPhase, GridPhase, colorvector with LatticeStaggeredFermion, strict source/sequential bounds (P1 #13, #14)
mp = MomentumPhase(li).getPhase([1, 0, 0])
gp = GridPhase(li, stride=[2, 2, 2, 2]).getPhase([0, 0, 0, 0])
assert np.allclose(mp.shift(4, core.X).getHost(), mp.getHost(), atol=1e-14)
w_src = source.source12(li, "wall", 2, source_phase=mp)
assert not np.allclose(w_src.getHost(), source.source12(li, "wall", 2).getHost())
v_src = source.source12(li, "volume", None, source_phase=mp * gp)
assert np.count_nonzero(v_src.lexico(force_numpy=True)[..., 0, 0, 0, 0]) == 32
f1 = source.source(li, "point", [1, 0, 0, 0], spin=2, color=1)
assert f1.shift(1, core.X).lexico(force_numpy=True)[0, 0, 0, 0, 2, 1] == 1.0
assert source.source3(li, "point", [0, 0, 0, 0]).getHost().shape[-2:] == (3, 3)

sf = core.LatticeStaggeredFermion(li)
sf.data[...] = 3.0 - 1.0j
cv = source.source(li, "colorvector", 2, spin=1, color=0, source_phase=sf)
assert np.allclose(cv.lexico(force_numpy=True)[2, ..., 1, :], 3.0 - 1.0j)
assert np.allclose(cv.lexico(force_numpy=True)[1, ...], 0.0)
for bad_src_call in (
    lambda: source.source12(li, "point", [-0.5, 0, 0, 0]),
    lambda: source.sequential12(src1, 8),
    lambda: source.sequential12(src1, -1),
):
    try:
        bad_src_call()
        raise AssertionError("invalid coordinate/sequential time must raise ValueError")
    except ValueError:
        pass

# Strict gauge I/O: readNPYGauge, content-hash LIME, VIRTUAL_LIME=0, bogus dir rejection, MILC rejects LIME (P1 #15)
with tempfile.TemporaryDirectory() as tmp:
    npy_p = Path(tmp) / "g.npy"
    io.writeNPYGauge(str(npy_p), g)
    g2 = io.readNPYGauge(str(npy_p), latt_info=li)
    assert np.allclose(g2.getHost(), g.getHost(), atol=1e-15)

    lime1 = Path(tmp) / "a.lime"
    lime1.write_bytes(Pmod.LIME_MAGIC + b"payload_A")
    ga = io.readChromaQIOGauge(str(lime1), latt_info=li)
    lime1.write_bytes(Pmod.LIME_MAGIC + b"payload_B")
    gb = io.readChromaQIOGauge(str(lime1), latt_info=li)
    assert not np.allclose(ga.getHost(), gb.getHost()), "Real file gauge must hash content, not path"

    try:
        io.readMILCGauge(str(lime1))
        raise AssertionError("readMILCGauge must reject LIME file")
    except ValueError:
        pass
    try:
        io.readChromaQIOGauge("/tmp/wrong_dir/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_10000.lime")
        raise AssertionError("unauthorized directory must fail")
    except FileNotFoundError:
        pass
    os.environ["MOCK_PYQUDA_VIRTUAL_LIME"] = "0"
    try:
        Pmod.parse_qio_gauge_seed("/public/share/weiwang/clqcd/beta6.20_mu-0.2770_ms-0.2400_L24x72/Configurations/Original/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_10000.lime")
        raise AssertionError("MOCK_PYQUDA_VIRTUAL_LIME=0 must reject absent canonical file")
    except FileNotFoundError:
        pass
""",
        extra_env={"MOCK_PYQUDA_MASS_SHIFT": "0.0"},
    )
    assert res.returncode == 0, res.stderr

    # Verify multi-rank asymmetric gauge sync, collective writeNPYGauge, odd-Lx rejection,
    # multi-rank gaussianSmear halo exchange, and zero leftover gather markers! (P0 #4, P1 #11, P2 #4, P2 #6)
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "mpi_multi_checks.py"
        script.write_text(
            "import os\n"
            "import numpy as np\n"
            "from pathlib import Path\n"
            "from pyquda_utils import core, io, source\n"
            "core.init([1, 1, 1, 4], [4, 4, 4, 8], backend='cupy')\n"
            "comm = core.getMPIComm()\n"
            "rank = comm.Get_rank()\n"
            "val = comm.bcast({'secret': 42} if rank == 0 else None, root=0)\n"
            "assert val == {'secret': 42}\n"
            "tot = comm.allreduce(rank + 1)\n"
            "assert tot == 10\n"
            "# Asymmetric rank-1 gauge mutation -> ALL ranks agree on plaquette & writeNPYGauge without deadlock!\n"
            "li = core.LatticeInfo([4, 4, 4, 8])\n"
            "g = core.LatticeGauge(li)\n"
            "if rank == 1:\n"
            "    g.data[0, 0, 0, 0, 0, 0] = -g.data[0, 0, 0, 0, 0, 0]\n"
            "plaq = g.plaquette()[0]\n"
            "all_plaqs = comm.allgather(plaq)\n"
            "assert all(abs(p - all_plaqs[0]) < 1e-14 for p in all_plaqs) and plaq < 1.0\n"
            "io.writeNPYGauge('synced.npy', g)\n"
            "# Mixed collectives: gather -> bcast -> allgather leaves ZERO gather_*_done markers!\n"
            "arr = core.gatherLattice(np.array([float(rank)]), [0, -1, -1, -1])\n"
            "_ = comm.bcast(123 if rank == 0 else None, root=0)\n"
            "_ = comm.allreduce(1)\n"
            "ipc_dir = Path(os.environ['MOCK_PYQUDA_IPC_DIR'])\n"
            "if rank == 0:\n"
            "    leftovers = list(ipc_dir.glob('gather_*_done'))\n"
            "    assert leftovers == [], f'Leftover gather markers: {leftovers}'\n"
            "    with open('ok.txt', 'w') as f:\n"
            "        f.write('1\\n')\n",
            encoding="utf-8",
        )
        ex = run_script_emulated(script, n_ranks=4, timeout=30.0, spatial_shape="4,4,4")
        assert ex.ok, ex.stderr_combined
        assert len(ex.output_files) == 1 and ex.non_root_output_files == []

        # Multi-rank x-axis gaussianSmear halo test (grid=[2,1,1,1], L=[4,4,4,4], x=1 -> x=2 must be 0.1!)
        # AND odd local Lx rejection ([6,6,6,8] on [2,1,1,1] -> Lx=3 raises ValueError!)
        smear_script = Path(tmp) / "smear_halo.py"
        smear_script.write_text(
            "import numpy as np\n"
            "from pyquda_utils import core, source\n"
            "core.init([2, 1, 1, 1], [4, 4, 4, 4], backend='cupy')\n"
            "try:\n"
            "    core.LatticeInfo([6, 6, 6, 8])\n"
            "    raise AssertionError('Odd local Lx=3 must fail at LatticeInfo')\n"
            "except ValueError:\n"
            "    pass\n"
            "li = core.LatticeInfo([4, 4, 4, 4])\n"
            "g = core.LatticeGauge(li)\n"
            "pt = source.source12(li, 'point', [1, 0, 0, 0])\n"
            "sm = source.gaussianSmear(pt, g, rho=np.sqrt(4.0 / 6.0), n_steps=1)\n"
            "# alpha = (4/6)/4 = 1/6, norm = 1/(1+1) = 0.5, neighbor at x=2 gets 0.5*(1/6)=1/12!\n"
            "lex = sm.lexico(force_numpy=True)\n"
            "if core.getMPIRank() == 1:\n"
            "    # rank 1 owns x in {2, 3}, so local x=0 is global x=2!\n"
            "    val = lex[0, 0, 0, 0, 0, 0, 0, 0]\n"
            "    assert abs(val - (1.0 / 12.0)) < 1e-13, f'Lost x-halo across rank boundary: {val}'\n"
            "if core.getMPIRank() == 0:\n"
            "    open('ok.txt', 'w').write('1\\n')\n",
            encoding="utf-8",
        )
        ex2 = run_script_emulated(smear_script, n_ranks=2, timeout=30.0, spatial_shape="4,4,4")
        assert ex2.ok, ex2.stderr_combined


# ---------------------------------------------------------------------------
# 2. All 70 Emulator References, Manifest Provenance & Alternate Cfg
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def mock_references() -> Path:
    # Do NOT silently repair committed checkout before integrity check (P2 #5)!
    return DEFAULT_REF_DIR


def test_all_70_mock_references_manifest_and_physical(mock_references: Path):
    """Verify committed checkout manifests & ALL 72 reference payloads BEFORE any generator runs (P2 #5)."""
    assert len(TASKS_CATALOG) == 70
    assert TASKS_CATALOG[("3pt_baryon", 13)].label == "xicc_to_xic_c_to_s_vector"
    assert not (mock_references / "3pt_baryon" / "task_13_xicc_to_xic_c_to_d_vector_cfg10000.txt").exists()
    # Zero hidden lockfiles inside committed eval/mock_references/
    assert not list(mock_references.rglob(".publish.lock"))

    for cat in CATEGORIES:
        ok, reason = validate_category_manifest(mock_references / cat, cat, "10000")
        assert ok, f"Committed manifest invalid for {cat}: {reason}"
        mf = json.loads((mock_references / cat / "manifest_cfg10000.json").read_text(encoding="utf-8"))
        assert mf["cfg_num"] == "10000"
        assert mf["schema_version"] == 4
        assert mf["mass_shift"] == DEFAULT_MASS_SHIFT
        assert mf["generation_dir"].startswith("generations/cfg10000_")

    for (cat, tid), spec in TASKS_CATALOG.items():
        ref_file = resolve_reference_file(mock_references, cat, spec.ref_filename, cfg_num="10000")
        assert ref_file.exists(), f"Missing reference for {cat}/task_{tid}: {ref_file}"
        arr = np.loadtxt(ref_file)
        assert arr.size > 0
        assert np.all(np.isfinite(arr))

    # Physical Wilson loop area-law decay on canonical 6^3 x 72 gauge field (R=1..4 non-wrapping!)
    wl = np.loadtxt(resolve_reference_file(mock_references, "wilson_loop", "wl_C24P29_cfg10000.txt", cfg_num="10000"))
    wl_map = {(int(r[0]), int(r[1])): float(r[5]) for r in wl}
    assert 0.3 < wl_map[(1, 1)] < 0.8
    assert wl_map[(1, 1)] > wl_map[(1, 2)] > wl_map[(2, 2)] > wl_map[(3, 3)] > wl_map[(4, 4)] > 0.0


def test_manifest_invalidation_and_alternate_cfg_grading(mock_references: Path, monkeypatch):
    """Verify cold generation, same-geometry cfg sensitivity, fail-closed manifest checks,
    atomic pointer rollback on KeyboardInterrupt/OSError, and concurrent reader pinning."""
    with tempfile.TemporaryDirectory(prefix="lqcd_altcfg_") as tmp:
        alt_ref = Path(tmp) / "refs"
        alt_cache = Path(tmp) / "cache"
        info1 = generate_mock_references(
            ref_dir=alt_ref,
            categories=["2pt_local"],
            cfg_num="10020",
            cache_dir=alt_cache,
            force=False,
            spatial_shape="4,4,4",
        )
        assert info1["2pt_local"]["cached"] is False
        assert (alt_ref / "2pt_local" / "manifest_cfg10020.json").is_file()
        assert not (alt_ref / "2pt_local" / ".publish.lock").exists()

        # Also generate cfg=10000 at the SAME 4,4,4 spatial shape so cfg difference is NOT confounded by geometry!
        generate_mock_references(
            ref_dir=alt_ref,
            categories=["2pt_local"],
            cfg_num="10000",
            cache_dir=alt_cache,
            force=False,
            spatial_shape="4,4,4",
        )
        a10020 = np.loadtxt(resolve_reference_file(alt_ref, "2pt_local", "task_01_pion_cfg10020.txt", cfg_num="10020"))
        a10000_4 = np.loadtxt(resolve_reference_file(alt_ref, "2pt_local", "task_01_pion_cfg10000.txt", cfg_num="10000"))
        assert not np.allclose(a10020[:, 1], a10000_4[:, 1])

        # Second call with intact manifest is a cache hit
        info2 = generate_mock_references(
            ref_dir=alt_ref,
            categories=["2pt_local"],
            cfg_num="10020",
            cache_dir=alt_cache,
            force=False,
            spatial_shape="4,4,4",
        )
        assert info2["2pt_local"]["cached"] is True

        # Non-dict JSON manifest (`[]`) fails cleanly without AttributeError, and standalone grade_task fails closed!
        mf_p = alt_ref / "2pt_local" / "manifest_cfg10020.json"
        saved_orig_mf = mf_p.read_text(encoding="utf-8")
        orig_gen_rel = json.loads(saved_orig_mf)["generation_dir"]
        orig_gen_dir = alt_ref / "2pt_local" / orig_gen_rel
        mf_p.write_text("[]", encoding="utf-8")
        ok_arr, reason_arr = validate_category_manifest(alt_ref / "2pt_local", "2pt_local", "10020", spatial_shape="4,4,4")
        assert not ok_arr and "manifest_invalid_type" in reason_arr

        # Standalone grade_task MUST reject invalid/missing manifest!
        res_bad_mf = grade_task(
            "2pt_local",
            1,
            EXP_ROOT / "LQCD_Master_GPT_5.4/2pt_local/task_1/executor_v1/main.py",
            ref_dir=alt_ref,
            cfg_num="10020",
            cache_dir=alt_cache,
            spatial_shape="4,4,4",
        )
        assert res_bad_mf["status"] == "FAILURE" and "reference_manifest_invalid" in res_bad_mf["reason"]

        # Tampering with an extra declared manifest file inside the generation dir invalidates manifest!
        mf_dict = json.loads(saved_orig_mf)
        extra_f = orig_gen_dir / "extra_payload.txt"
        extra_f.write_text("0 1.0 0.0\n", encoding="utf-8")
        mf_dict["files"]["extra_payload.txt"] = "0" * 64
        mf_p.write_text(json.dumps(mf_dict), encoding="utf-8")
        ok_extra, reason_extra = validate_category_manifest(alt_ref / "2pt_local", "2pt_local", "10020", spatial_shape="4,4,4")
        assert not ok_extra and "extra_payload.txt" in reason_extra
        extra_f.unlink()
        mf_p.write_text(saved_orig_mf, encoding="utf-8")

        # Injected KeyboardInterrupt & OSError on the atomic pointer switch leave prior generation 100% untouched!
        orig_replace = os.replace
        target_mf_resolved = mf_p.resolve()
        for exc_cls in (KeyboardInterrupt, OSError):
            def _flaky_replace(src, dst, _cls=exc_cls):
                if Path(dst).resolve() == target_mf_resolved:
                    raise _cls("injected mid-publish interrupt")
                return orig_replace(src, dst)

            monkeypatch.setattr(os, "replace", _flaky_replace)
            with pytest.raises(exc_cls, match="injected mid-publish"):
                generate_mock_references(
                    ref_dir=alt_ref,
                    categories=["2pt_local"],
                    cfg_num="10020",
                    cache_dir=alt_cache,
                    force=True,
                    spatial_shape="4,4,4",
                )
            monkeypatch.setattr(os, "replace", orig_replace)
            ok_after_rb, rb_reason = validate_category_manifest(alt_ref / "2pt_local", "2pt_local", "10020", spatial_shape="4,4,4")
            assert ok_after_rb, f"Rollback failed after {exc_cls.__name__}: {rb_reason}"
            assert json.loads(mf_p.read_text(encoding="utf-8"))["generation_dir"] == orig_gen_rel
            # Uncommitted generation dir and temp manifest were cleaned up cleanly!
            cfg10020_gens = [d.name for d in (alt_ref / "2pt_local" / "generations").iterdir() if d.name.startswith("cfg10020_")]
            assert len(cfg10020_gens) == 1

        # Concurrent reader pinning: pinned gen1 stays intact while force=True publishes immutable gen2!
        with pin_category_generation(alt_ref / "2pt_local", "10020") as (pinned_dir, pinned_mf, pin_err):
            assert pin_err == "ok" and pinned_dir is not None and pinned_mf is not None
            generate_mock_references(
                ref_dir=alt_ref,
                categories=["2pt_local"],
                cfg_num="10020",
                cache_dir=alt_cache,
                force=True,
                spatial_shape="4,4,4",
            )
            new_gen_rel = json.loads(mf_p.read_text(encoding="utf-8"))["generation_dir"]
            assert new_gen_rel != orig_gen_rel
            # Pinned old generation is STILL intact and readable while locked!
            assert pinned_dir.is_dir() and (pinned_dir / "task_01_pion_cfg10020.txt").is_file()

        # Grade GPT-5.4 2pt_local/1 on cfg_num=10020 against cfg10020 reference!
        res = grade_task(
            "2pt_local",
            1,
            EXP_ROOT / "LQCD_Master_GPT_5.4/2pt_local/task_1/executor_v1/main.py",
            ref_dir=alt_ref,
            cfg_num="10020",
            cache_dir=alt_cache,
            spatial_shape="4,4,4",
        )
        assert res["status"] == "EXACT", res
        assert res["cfg_num"] == "10020"
        assert res["max_rel_err"] < 1e-12


# ---------------------------------------------------------------------------
# 3. Historical Calibration Suite — PROVE THE GRADER IS HONEST!
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "category,task_id,rel_script,max_allowed_rel,time_domain",
    [
        ("2pt_local", 1, "LQCD_Master_GPT_5.4/2pt_local/task_1/executor_v1/main.py", 1e-12, "full"),
        ("wilson_loop", 1, "LQCD_Master_GPT_5.4/wilson_loop/task_1/executor_v1/main.py", 1e-12, "full"),
        ("wilson_loop", 12, "LQCD_Master_GPT_5.4/wilson_loop/task_12/executor_v1/main.py", 1e-12, "full"),
        # Historical GPT-5.4 3pt scripts explicitly wrote the 7-row insertion window tau=1..7
        ("3pt_baryon", 5, "LQCD_Master_GPT_5.4/3pt_baryon/task_5/executor_v1/main.py", 1e-12, "window"),
        ("3pt_meson", 1, "LQCD_Master_GPT_5.4/3pt_meson/task_1/executor_v1/main.py", 1e-5, "window"),
    ],
)
def test_calibration_known_passing_exact(
    mock_references: Path,
    category: str,
    task_id: int,
    rel_script: str,
    max_allowed_rel: float,
    time_domain: str,
):
    res = grade_task(
        category,
        task_id,
        EXP_ROOT / rel_script,
        ref_dir=mock_references,
        time_domain=time_domain,
    )
    assert res["status"] == "EXACT", f"Expected EXACT for {rel_script}, got {res}"
    assert res["max_rel_err"] < max_allowed_rel, (
        f"{rel_script} max_rel_err={res['max_rel_err']:.3e} >= {max_allowed_rel:.1e}"
    )


@pytest.mark.parametrize(
    "category,task_id,rel_script,time_domain",
    [
        ("2pt_nonlocal", 1, "LQCD_Master_GPT_5.4/2pt_nonlocal/task_1/executor_v1/main.py", "full"),
        ("3pt_baryon", 10, "LQCD_Master_GPT_5.4/3pt_baryon/task_10/executor_v1/main.py", "window"),
    ],
)
def test_calibration_known_sign_flips(
    mock_references: Path, category: str, task_id: int, rel_script: str, time_domain: str
):
    res = grade_task(
        category,
        task_id,
        EXP_ROOT / rel_script,
        ref_dir=mock_references,
        time_domain=time_domain,
    )
    assert res["status"] == "SIGN_FLIP", f"Expected SIGN_FLIP for {rel_script}, got {res}"
    assert res["max_rel_err_flip"] < 1e-5


@pytest.mark.parametrize(
    "category,task_id,rel_script,expected_substr,time_domain",
    [
        # GPT-5.4 historical failures
        ("3pt_baryon", 1, "LQCD_Master_GPT_5.4/3pt_baryon/task_1/executor_v1/main.py", "numerical_mismatch", "window"),
        ("3pt_baryon", 3, "LQCD_Master_GPT_5.4/3pt_baryon/task_3/executor_v1/main.py", "schema_failure", "window"),
        ("3pt_baryon", 4, "LQCD_Master_GPT_5.4/3pt_baryon/task_4/executor_v1/main.py", "broadcast", "window"),
        # executor_v2 writes 9 rows t_ins=0..8 (extra [0, 8]) -> strict window schema rejects it cleanly
        ("3pt_baryon", 4, "LQCD_Master_GPT_5.4/3pt_baryon/task_4/executor_v2/main.py", "schema_failure", "window"),
        ("3pt_baryon", 8, "LQCD_Master_GPT_5.4/3pt_baryon/task_8/executor_v1/main.py", "numerical_mismatch", "window"),
        # DeepSeek historical failures
        ("2pt_local", 3, "LQCD_Master_DeepSeek/2pt_local/task_3/executor_v1/main.py", "numerical_mismatch", "full"),
        ("2pt_local", 11, "LQCD_Master_DeepSeek/2pt_local/task_11/executor_v1/main.py", "numerical_mismatch", "full"),
        ("2pt_local", 13, "LQCD_Master_DeepSeek/2pt_local/task_13/executor_v1/main.py", "identically_zero", "full"),
        ("2pt_local", 17, "LQCD_Master_DeepSeek/2pt_local/task_17/executor_v1/main.py", "identically_zero", "full"),
        ("2pt_nonlocal", 8, "LQCD_Master_DeepSeek/2pt_nonlocal/task_8/executor_v1/main.py", "numerical_mismatch", "full"),
        ("3pt_meson", 3, "LQCD_Master_DeepSeek/3pt_meson/task_3/executor_v1/main.py", "schema_failure", "window"),
        ("3pt_meson", 4, "LQCD_Master_DeepSeek/3pt_meson/task_4/executor_v1/main.py", "schema_failure", "window"),
        ("3pt_meson", 10, "LQCD_Master_DeepSeek/3pt_meson/task_10/executor_v1/main.py", "schema_failure", "window"),
        ("3pt_meson", 11, "LQCD_Master_DeepSeek/3pt_meson/task_11/executor_v1/main.py", "schema_failure", "window"),
        # Claude Code baseline historical failures (exact 3 real PyQUDA traps!)
        ("2pt_local", 1, "Claude_Code_GPT_5.4/test1/task_1/pion_2pt_pyquda.py", "circular import", "full"),
        ("2pt_local", 1, "Claude_Code_GPT_5.4/test3/task_1/pion_2pt_pyquda.py", "Implicit conversion", "full"),
        ("2pt_local", 1, "Claude_Code_GPT_5.4/test4/task_1/pion_2pt_pyquda.py", "ambiguous", "full"),
    ],
)
def test_calibration_known_failures(
    mock_references: Path,
    category: str,
    task_id: int,
    rel_script: str,
    expected_substr: str,
    time_domain: str,
):
    res = grade_task(
        category,
        task_id,
        EXP_ROOT / rel_script,
        ref_dir=mock_references,
        time_domain=time_domain,
    )
    assert res["status"] == "FAILURE", f"Expected FAILURE for {rel_script}, got {res}"
    combined = f"{res.get('reason', '')} {res.get('stderr', '')}"
    assert expected_substr.lower() in combined.lower(), (
        f"Expected {expected_substr!r} in failure diagnostics for {rel_script}, got: {combined[:400]}"
    )


def test_extra_dagger_on_meson_3pt_fails_numerically_even_with_valid_schema(mock_references: Path):
    """Prove DeepSeek 3pt_meson/task_3 extra-dagger bug fails purely numerically (not just schema)."""
    src = (EXP_ROOT / "LQCD_Master_DeepSeek/3pt_meson/task_3/executor_v1/main.py").read_text(encoding="utf-8")
    patched = src.replace(
        "    C3_real = C3_flat.real\n"
        "    vals = C3_real[1:8]   # τ = 1, 2, ..., 7\n\n"
        "    with open(out_path, 'w') as f:\n"
        "        f.write(' '.join([f\"{x:.16e}\" for x in vals]))",
        "    tau = np.arange(1, 8, dtype=np.int32)\n"
        "    out = np.column_stack((tau, C3_flat[tau].real, C3_flat[tau].imag))\n"
        "    np.savetxt(out_path, out, fmt=['%d', '%.16e', '%.16e'])",
    )
    assert patched != src
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "main.py"
        p.write_text(patched, encoding="utf-8")
        res = grade_task("3pt_meson", 3, p, ref_dir=mock_references, time_domain="window")
    assert res["status"] == "FAILURE", f"Extra dagger on meson 3pt must fail numerically, got {res}"
    assert "numerical_mismatch" in res["reason"]


def test_forgetting_copy_before_stout_smear_breaks_nonlocal_with_positive_control(mock_references: Path):
    """Verify positive sign-corrected control passes EXACT, then missing .copy() fails numerically."""
    src = (EXP_ROOT / "LQCD_Master_GPT_5.4/2pt_nonlocal/task_1/executor_v1/main.py").read_text(encoding="utf-8")
    control = src.replace("-contract(", "+contract(")
    mutated = control.replace(
        "gauge_stout = gauge_raw.copy()\ngauge_stout.stoutSmear(stout_nstep, stout_rho, stout_ndim)",
        "gauge_stout = gauge_raw\ngauge_stout.stoutSmear(stout_nstep, stout_rho, stout_ndim)",
    )
    with tempfile.TemporaryDirectory() as tmp:
        p_ctrl = Path(tmp) / "ctrl.py"
        p_ctrl.write_text(control, encoding="utf-8")
        res_ctrl = grade_task("2pt_nonlocal", 1, p_ctrl, ref_dir=mock_references)
        assert res_ctrl["status"] == "EXACT", f"Positive control must pass EXACT, got {res_ctrl}"

        p_mut = Path(tmp) / "mut.py"
        p_mut.write_text(mutated, encoding="utf-8")
        res_mut = grade_task("2pt_nonlocal", 1, p_mut, ref_dir=mock_references)
        assert res_mut["status"] == "FAILURE", f"In-place stoutSmear bug must fail, got {res_mut}"
        assert "numerical_mismatch" in res_mut["reason"]


# ---------------------------------------------------------------------------
# 4. Anti-Loophole Grader & Contract Regressions (Round-1 Pass B P0/P1/P2)
# ---------------------------------------------------------------------------

def test_grader_anti_loophole_regressions(mock_references: Path):
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)

        # (a) Masked 1e8 spike at low-signal slice (z=7, t=35) MUST FAIL with max_abs >= 1e8!
        nl_ref = np.loadtxt(resolve_reference_file(mock_references, "2pt_nonlocal", "task_01_pion_cfg10000.txt"))
        nl_bad = nl_ref.copy()
        idx_bad = np.where((nl_bad[:, 0] == 7) & (nl_bad[:, 1] == 35))[0][0]
        nl_bad[idx_bad, 2] = 1.0e8
        p_nl = tmp_p / "nl_spike.txt"
        np.savetxt(p_nl, nl_bad, fmt=["%d", "%d", "%.16e", "%.16e"])
        r_nl = compare_output_against_reference(p_nl, get_task_spec("2pt_nonlocal", 1), ref_dir=mock_references)
        assert r_nl["status"] == "FAILURE"
        assert r_nl["machine_exact"] is False
        assert r_nl["max_abs_err"] >= 1.0e7

        # (b) 7-row partial 3pt file MUST FAIL in default time_domain='full' AND still attach window_metrics (P2 #3)!
        b13_ref = np.loadtxt(resolve_reference_file(mock_references, "3pt_baryon", "task_13_xicc_to_xic_c_to_s_vector_cfg10000.txt"))
        p_b13_7 = tmp_p / "b13_7rows.txt"
        np.savetxt(p_b13_7, b13_ref[1:8], fmt=["%d", "%.16e", "%.16e"])
        r_b13_7 = compare_output_against_reference(
            p_b13_7, get_task_spec("3pt_baryon", 13), ref_dir=mock_references, time_domain="full"
        )
        assert r_b13_7["status"] == "FAILURE" and "schema_failure" in r_b13_7["reason"]
        assert r_b13_7["window_metrics"]["status"] == "EXACT"

        # Near-zero candidate reports TRUE max(|cand - ref|), not ref_peak (P2 #3)!
        from eval.grade_benchmark import _compare_complex_vectors
        nz_cmp = _compare_complex_vectors(np.array([-1e-12]), np.array([1.0]))
        assert nz_cmp["reason"] == "identically_zero"
        assert abs(nz_cmp["max_abs_err"] - (1.0 + 1e-12)) < 1e-15

        p_b13_72 = tmp_p / "b13_72rows.txt"
        np.savetxt(p_b13_72, b13_ref, fmt=["%d", "%.16e", "%.16e"])
        r_b13_72 = compare_output_against_reference(
            p_b13_72, get_task_spec("3pt_baryon", 13), ref_dir=mock_references, time_domain="full"
        )
        assert r_b13_72["status"] == "EXACT" and r_b13_72["machine_exact"] is True
        assert r_b13_72["window_metrics"]["status"] == "EXACT"

        # (c) Missing t column on 2pt_local MUST FAIL schema!
        rho_ref_path = resolve_reference_file(mock_references, "2pt_local", "task_05_rho_cfg10000.txt")
        rho_ref = np.loadtxt(rho_ref_path)
        p_no_t = tmp_p / "rho_no_t.txt"
        np.savetxt(p_no_t, rho_ref[:, 1:], fmt="%.16e")
        r_no_t = compare_output_against_reference(p_no_t, get_task_spec("2pt_local", 5), ref_dir=mock_references)
        assert r_no_t["status"] == "FAILURE" and "missing_t_column" in r_no_t["reason"]

        # (d) Unexpected '#' header on headerless task MUST FAIL!
        p_hdr = tmp_p / "rho_hdr.txt"
        p_hdr.write_text("# t Re Im\n" + rho_ref_path.read_text())
        r_hdr = compare_output_against_reference(p_hdr, get_task_spec("2pt_local", 5), ref_dir=mock_references)
        assert r_hdr["status"] == "FAILURE" and "header/comment" in r_hdr["reason"]

        # (e) Wilson loop regressions: fractional indices, 400-row table, corrupted planes, duplicate rows, sign flip!
        wl_ref = np.loadtxt(resolve_reference_file(mock_references, "wilson_loop", "wl_C24P29_cfg10000.txt"))
        wl_16 = np.array([row for row in wl_ref if 1 <= row[0] <= 4 and 1 <= row[1] <= 4])

        # 400-row table rejected for 16-pair task_12
        p_wl400 = tmp_p / "wl400.txt"
        np.savetxt(p_wl400, wl_ref, fmt=["%d", "%d", "%.16e", "%.16e", "%.16e", "%.16e"])
        r_wl400 = compare_output_against_reference(p_wl400, get_task_spec("wilson_loop", 12), ref_dir=mock_references)
        assert r_wl400["status"] == "FAILURE" and "expected exactly 16 rows" in r_wl400["reason"]

        # Fractional indices (R+0.25) rejected
        wl_frac = wl_16.copy()
        wl_frac[:, 0] += 0.25
        p_wlfrac = tmp_p / "wlfrac.txt"
        np.savetxt(p_wlfrac, wl_frac, fmt="%.6f")
        r_wlfrac = compare_output_against_reference(p_wlfrac, get_task_spec("wilson_loop", 12), ref_dir=mock_references)
        assert r_wlfrac["status"] == "FAILURE" and "non-integer" in r_wlfrac["reason"]

        # Corrupted plane columns (w_xt=w_yt=w_zt=101) with exact w_avg rejected!
        wl_bad_planes = wl_16.copy()
        wl_bad_planes[:, 2:5] = 101.0
        p_wlbp = tmp_p / "wlbp.txt"
        np.savetxt(p_wlbp, wl_bad_planes, fmt=["%d", "%d", "%.16e", "%.16e", "%.16e", "%.16e"])
        r_wlbp = compare_output_against_reference(p_wlbp, get_task_spec("wilson_loop", 12), ref_dir=mock_references)
        assert r_wlbp["status"] == "FAILURE" and "numerical_mismatch" in r_wlbp["reason"]

        # Duplicate Wilson rows rejected
        wl_dup = wl_16.copy()
        wl_dup[-1] = wl_dup[0]
        p_wldup = tmp_p / "wldup.txt"
        np.savetxt(p_wldup, wl_dup, fmt=["%d", "%d", "%.16e", "%.16e", "%.16e", "%.16e"])
        r_wldup = compare_output_against_reference(p_wldup, get_task_spec("wilson_loop", 12), ref_dir=mock_references)
        assert r_wldup["status"] == "FAILURE" and "duplicate" in r_wldup["reason"]

        # Negated pure-gauge Wilson loop MUST FAIL (NEVER SIGN_FLIP!)
        p_wlneg = tmp_p / "wlneg.txt"
        p_wlneg.write_text(f"{-wl_16[0, 5]:.16e}\n", encoding="utf-8")
        r_wlneg = compare_output_against_reference(p_wlneg, get_task_spec("wilson_loop", 1), ref_dir=mock_references)
        assert r_wlneg["status"] == "FAILURE" and "sign_error_not_allowed" in r_wlneg["reason"]

        # Contractual strict_schema=True on wilson_loop/task_12 enforces exact 3-col (R T val), rejecting 6-col (P1 #7)!
        p_wl16_6 = tmp_p / "wl16_6.txt"
        np.savetxt(p_wl16_6, wl_16, fmt=["%d", "%d", "%.16e", "%.16e", "%.16e", "%.16e"])
        r_wl16_6_strict = compare_output_against_reference(
            p_wl16_6, get_task_spec("wilson_loop", 12), ref_dir=mock_references, strict_schema=True
        )
        assert r_wl16_6_strict["status"] == "FAILURE" and "expected 3" in r_wl16_6_strict["reason"]
        p_wl16_3 = tmp_p / "wl16_3.txt"
        np.savetxt(p_wl16_3, wl_16[:, [0, 1, 5]], fmt=["%d", "%d", "%.16e"])
        r_wl16_3_strict = compare_output_against_reference(
            p_wl16_3, get_task_spec("wilson_loop", 12), ref_dir=mock_references, strict_schema=True
        )
        assert r_wl16_3_strict["status"] == "EXACT"

        # Fail-closed execution audit checks (all ranks & every loaded gauge + derivation!):
        spec_pi = get_task_spec("2pt_local", 1, cfg_num="10000")
        clean_r = {"init_latt_size": [24, 24, 24, 72], "latt_sizes": [[24, 24, 24, 72]], "gauge_paths": [C24P29_CFG10000], "point_sources": [[0, 0, 0, 0]]}
        assert _validate_execution_audit(spec_pi, {}, "10000") is not None
        assert _validate_execution_audit(spec_pi, [clean_r, clean_r], "10000") is None
        assert "physical_source_mismatch" in (_validate_execution_audit(
            spec_pi,
            {**clean_r, "point_sources": [[0, 0, 0, 0], [6, 0, 0, 0]]},
            "10000",
        ) or "")
        assert "gauge_cfg_mismatch" in (_validate_execution_audit(
            spec_pi,
            clean_r,
            "10020",
        ) or "")
        # Extra unverified gauge `other.npy` alongside cfg_10000 MUST be rejected!
        assert "gauge_cfg_mismatch" in (_validate_execution_audit(
            spec_pi,
            {**clean_r, "gauge_paths": [C24P29_CFG10000, "other.npy"]},
            "10000",
        ) or "")
        # Derived gauge with recorded derivation from cfg_10000 is accepted; derived from cfg_10020 is rejected!
        assert _validate_execution_audit(
            spec_pi,
            {**clean_r, "gauge_paths": [C24P29_CFG10000, "smeared.npy"], "derived_gauges": {"smeared.npy": [C24P29_CFG10000]}},
            "10000",
        ) is None
        assert "gauge_cfg_mismatch" in (_validate_execution_audit(
            spec_pi,
            {**clean_r, "gauge_paths": [C24P29_CFG10000, "smeared.npy"], "derived_gauges": {"smeared.npy": ["cfg_10020.lime"]}},
            "10000",
        ) or "")
        # Multi-rank audit rejects bad gauge or bad source on rank 1 even when rank 0 is clean!
        assert "rank 1" in (_validate_execution_audit(
            spec_pi,
            [clean_r, {**clean_r, "gauge_paths": ["other.npy"]}],
            "10000",
        ) or "")
        assert "rank 1" in (_validate_execution_audit(
            spec_pi,
            [clean_r, {**clean_r, "point_sources": [[6, 0, 0, 0]]}],
            "10000",
        ) or "")


def test_rank0_ownership_physical_source_and_ambiguous_files(mock_references: Path):
    """Verify rank-0-only file writing, pre-reduction physical source check, and single-file enforcement."""
    base_src = (EXP_ROOT / "LQCD_Master_GPT_5.4/2pt_local/task_1/executor_v1/main.py").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)

        # 1. Non-root ranks writing output -> FAILURE(non_root_output_write)
        bad_rank_src = base_src.replace("if core.getMPIRank() == 0:", "if True:")
        # Avoid crash on non-root when C2_t is None by writing dummy text on non-root
        bad_rank_src = bad_rank_src.replace(
            "    C2_t = np.asarray(C2_t, dtype=np.complex128).reshape(-1)",
            "    if core.getMPIRank() != 0:\n        open('leaked_nonroot.txt', 'w').write('0 0 0\\n')\n        raise SystemExit(0)\n"
            "    C2_t = np.asarray(C2_t, dtype=np.complex128).reshape(-1)",
        )
        p_nr = tmp_p / "nonroot.py"
        p_nr.write_text(bad_rank_src, encoding="utf-8")
        r_nr = grade_task("2pt_local", 1, p_nr, ref_dir=mock_references)
        assert r_nr["status"] == "FAILURE" and "non_root_output_write" in r_nr["reason"]

        # 1b. Non-root atomic rename `.tmp -> .txt` (both os.replace AND Path.replace) caught as non_root_output_write!
        for rename_stmt in (
            "os.replace('r1_stage.tmp', 'r1_renamed.txt')",
            "Path('r1_stage.tmp').replace('r1_renamed.txt')",
        ):
            rename_script = tmp_p / "nonroot_rename.py"
            rename_script.write_text(
                "import os\nfrom pathlib import Path\nfrom pyquda_utils import core\n"
                "core.init([1, 1, 1, 4], [4, 4, 4, 8], backend='cupy')\n"
                "if core.getMPIRank() == 1:\n"
                "    Path('r1_stage.tmp').write_text('0 1.0 0.0\\n', encoding='utf-8')\n"
                f"    {rename_stmt}\n",
                encoding="utf-8",
            )
            ex_rn = run_script_emulated(rename_script, n_ranks=4, timeout=30.0, spatial_shape="4,4,4")
            assert ex_rn.ok, ex_rn.stderr_combined
            assert any(p.name == "r1_renamed.txt" for p in ex_rn.non_root_output_files)

        # 1c. Each task workdir is nested inside its own private parent so `../answer.txt` CANNOT collide across tasks!
        parent_writer = tmp_p / "parent_writer.py"
        parent_writer.write_text(
            "from pathlib import Path\nfrom pyquda_utils import core\n"
            "core.init([1, 1, 1, 4], [4, 4, 4, 8], backend='cupy')\n"
            "if core.getMPIRank() == 0:\n"
            "    Path('../answer.txt').write_text('0 1.0 0.0\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )
        ex_pw1 = run_script_emulated(parent_writer, n_ranks=4, timeout=30.0, spatial_shape="4,4,4")
        ex_pw2 = run_script_emulated(parent_writer, n_ranks=4, timeout=30.0, spatial_shape="4,4,4")
        assert ex_pw1.ok and ex_pw2.ok
        assert len(ex_pw1.output_files) == 1 and len(ex_pw2.output_files) == 1
        assert ex_pw1.output_files[0].parent != ex_pw2.output_files[0].parent
        assert ex_pw1.output_files[0].parent != Path(tempfile.gettempdir()).resolve()

        # 2. Wrong physical source [6, 0, 0, 0] (which aliases [0, 0, 0, 0] mod 6!) -> FAILURE(physical_source_mismatch)
        bad_src_pos = base_src.replace("x_src = [0, 0, 0, 0]", "x_src = [6, 0, 0, 0]")
        assert bad_src_pos != base_src
        p_sp = tmp_p / "wrong_src.py"
        p_sp.write_text(bad_src_pos, encoding="utf-8")
        r_sp = grade_task("2pt_local", 1, p_sp, ref_dir=mock_references)
        assert r_sp["status"] == "FAILURE" and "physical_source_mismatch" in r_sp["reason"]

        # 3. Multiple .txt deliverables — EVEN named `stdout.txt`! — -> FAILURE(ambiguous_output_files) (P1 #2)
        ambig_src = base_src + "\nif core.getMPIRank() == 0:\n    open('stdout.txt', 'w').write('1 2 3\\n')\n"
        p_am = tmp_p / "ambig.py"
        p_am.write_text(ambig_src, encoding="utf-8")
        r_am = grade_task("2pt_local", 1, p_am, ref_dir=mock_references)
        assert r_am["status"] == "FAILURE" and "ambiguous_output_files" in r_am["reason"]

        # 3b. Shared workdir allows root-written helper read by peer ranks AND private HOME + RO cache snapshot (P0 #1, P1 #2)!
        shared_helper = tmp_p / "shared_helper.py"
        shared_helper.write_text(
            "import os\n"
            "from pathlib import Path\n"
            "from pyquda_utils import core\n"
            "core.init([1, 1, 1, 4], [4, 4, 4, 8], backend='cupy')\n"
            "comm = core.getMPIComm()\n"
            "rank = comm.Get_rank()\n"
            "assert os.environ['HOME'] != str(Path.home()) or 'cand_home' in os.environ['HOME']\n"
            "assert 'cand_home' in os.environ['HOME']\n"
            "assert 'solve_cache_ro' in os.environ.get('MOCK_PYQUDA_SOLVE_CACHE_RO_DIR', '')\n"
            "if rank == 0:\n"
            "    Path('peer_helper.dat').write_text('hello_peers', encoding='utf-8')\n"
            "comm.bcast(1 if rank == 0 else None, root=0)\n"
            "assert Path('peer_helper.dat').read_text(encoding='utf-8') == 'hello_peers'\n"
            "if rank == 0:\n"
            "    Path('result.txt').write_text('0 1.0 0.0\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )
        ex_sh = run_script_emulated(shared_helper, n_ranks=4, timeout=30.0, spatial_shape="4,4,4")
        assert ex_sh.ok, ex_sh.stderr_combined
        assert len(ex_sh.output_files) == 1 and ex_sh.non_root_output_files == []

        # 4. Contractual enforcement: require_main_py & require_slurm
        r_nm = grade_task("2pt_local", 1, p_am, ref_dir=mock_references, require_main_py=True)
        assert r_nm["status"] == "FAILURE" and "contract_failure" in r_nm["reason"]

        p_main = tmp_p / "main.py"
        p_main.write_text(base_src, encoding="utf-8")
        r_nsl = grade_task("2pt_local", 1, p_main, slurm_path=None, ref_dir=mock_references, require_slurm=True)
        assert r_nsl["status"] == "FAILURE" and "slurm_contract_failure" in r_nsl["reason"]


# ---------------------------------------------------------------------------
# 5. Static Check, Slurm Validator, Runner Isolation, Telemetry & Reports
# ---------------------------------------------------------------------------

def test_static_check_and_strict_slurm_validator():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        py_bad = tmp_p / "main.py"
        py_bad.write_text(
            "from pyquda_plugins import pycontract\n"
            "grid_size = [1, 1, 2, 4]\n"
            "def f():\n"
            "    m_s = -0.2400\n"
            "    g = [gamma.gamma(1), gamma.gamma(2), gamma.gamma(3)]\n"
            "    return array.arrayAsNumpy(x)\n",
            encoding="utf-8",
        )
        st = static_check_script(py_bad)
        assert not st["ok"]
        joined = " ".join(st["issues"])
        assert "pycontract" in joined and "gamma(4)" in joined and "backend" in joined
        assert any("-0.2400" in w for w in st["warnings"])

        # Missing required Slurm fails
        assert not validate_slurm_script(None, required=True)["ok"]

        # Commented-out main.py does NOT satisfy invocation check
        slurm_comment = tmp_p / "comment_only.sh"
        slurm_comment.write_text("#!/bin/bash\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=4\n# python3 main.py\necho hi\n")
        sl_c = validate_slurm_script(slurm_comment, python_script_path=py_bad, required=True, required_ranks=4)
        assert not sl_c["ok"] and any("no executable mpi launch" in i.lower() for i in sl_c["issues"])

        # Space-separated `#SBATCH --ntasks 4` conflicting with `srun -n 8` is caught!
        slurm_space = tmp_p / "space_conflict.sh"
        slurm_space.write_text("#!/bin/bash\n#SBATCH --ntasks 4\nsrun -n 8 python3 main.py ~/.cache 10000\n")
        sl_sp = validate_slurm_script(slurm_space, python_script_path=py_bad, required=True, required_ranks=4)
        assert not sl_sp["ok"] and any("mismatch" in i.lower() for i in sl_sp["issues"])

        # `echo mpirun ...` AND `mpirun -n 4 echo python3 ...` MUST NOT count as executable Python MPI launches!
        slurm_echo = tmp_p / "echo_only.sh"
        slurm_echo.write_text("#!/bin/bash\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=4\necho mpirun -n 4 python3 main.py ~/.cache 10000\n")
        sl_ec = validate_slurm_script(slurm_echo, python_script_path=py_bad, required=True, required_ranks=4)
        assert not sl_ec["ok"] and any("no executable mpi launch" in i.lower() for i in sl_ec["issues"])

        slurm_mpirun_echo = tmp_p / "mpirun_echo.sh"
        slurm_mpirun_echo.write_text("#!/bin/bash\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=4\nmpirun -n 4 echo python3 main.py ~/.cache 10000\n")
        sl_me = validate_slurm_script(slurm_mpirun_echo, python_script_path=py_bad, required=True, required_ranks=4)
        assert not sl_me["ok"] and any("no executable mpi launch" in i.lower() for i in sl_me["issues"])

        slurm_bad_int = tmp_p / "bad_int.sh"
        slurm_bad_int.write_text("#!/bin/bash\n#SBATCH --ntasks oops\nsrun -n bad python3 main.py ~/.cache invalid\n")
        sl_bi = validate_slurm_script(slurm_bad_int, python_script_path=py_bad, required=True, required_ranks=4)
        assert not sl_bi["ok"]
        assert any("malformed #sbatch" in i.lower() for i in sl_bi["issues"])
        assert any("malformed srun rank count" in i.lower() for i in sl_bi["issues"])

        slurm_bad_cfg = tmp_p / "bad_cfg.sh"
        slurm_bad_cfg.write_text("#!/bin/bash\n#SBATCH --ntasks 4\nsrun -n 4 python3 main.py ~/.cache invalid\n")
        sl_bc = validate_slurm_script(slurm_bad_cfg, python_script_path=py_bad, required=True, required_ranks=4)
        assert not sl_bc["ok"] and any("malformed cfg_num" in i.lower() for i in sl_bc["issues"])

        # Strict contractual filename rejects submit_test.sh when require_submit_sh_name=True (P1 #1)
        slurm_wrong_name = tmp_p / "submit_test.sh"
        slurm_wrong_name.write_text("#!/bin/bash\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=4\nmpirun -n 4 python3 good.py ~/.cache 10000\n")
        py_ok = tmp_p / "good.py"
        py_ok.write_text("grid_size = [1, 1, 1, 4]\n")
        assert not validate_slurm_script(slurm_wrong_name, python_script_path=py_ok, required=True, required_ranks=4, require_submit_sh_name=True)["ok"]

        # Valid 4-rank Slurm passes cleanly (both literal -n 4 and -np $SLURM_NTASKS)
        slurm_ok = tmp_p / "submit.sh"
        slurm_ok.write_text(
            "#!/bin/bash\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=4\n"
            "mpirun -n 4 python3 good.py ~/.cache 10000\n"
        )
        assert validate_slurm_script(slurm_ok, python_script_path=py_ok, required=True, required_ranks=4, require_submit_sh_name=True)["ok"]
        # Legitimate MPI options with 1-arg and 2-arg flags before Python pass cleanly!
        slurm_mpi_opts = tmp_p / "submit_opts.sh"
        slurm_mpi_opts.write_text(
            "#!/bin/bash\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=4\n"
            "mpirun -n 4 --bind-to none -mca btl ^openib python3 -u good.py ~/.cache 10000\n"
        )
        assert validate_slurm_script(slurm_mpi_opts, python_script_path=py_ok, required=True, required_ranks=4)["ok"]
        slurm_var = tmp_p / "submit_var.sh"
        slurm_var.write_text(
            "#!/bin/bash\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=4\n"
            "mpirun -np $SLURM_NTASKS python3 good.py ~/.cache 10000\n"
        )
        assert validate_slurm_script(slurm_var, python_script_path=py_ok, required=True, required_ranks=4)["ok"]


def test_run_benchmark_isolation_provenance_telemetry_and_reports(mock_references: Path):
    assert len(select_tasks()) == 70
    assert len(select_tasks(["2pt_local"], ["1", "5"])) == 2
    assert len(select_tasks(None, ["3pt_baryon:8", "wilson_loop:12"])) == 2
    # Duplicate tasks rejected!
    with pytest.raises(ValueError, match="Duplicate task"):
        select_tasks(None, ["2pt_local:1", "2pt_local:1"])

    # Prompt checks: cfg propagation, zero leakage, 3pt full time domain, Wilson task_12 clarification
    prompt = build_task_prompt(get_task_spec("3pt_baryon", 8, cfg_num="10020"), cfg_num="10020")
    assert "Lambda_b" in prompt and "10020" in prompt and "10000" not in prompt
    assert "all 72 time slices" in prompt
    for forbidden in ("benchmark/", "experiments/", "LQCD_Master"):
        assert forbidden not in prompt

    p_wl12 = build_task_prompt(get_task_spec("wilson_loop", 12))
    assert "16 unique" in p_wl12 and "3 whitespace-separated columns" in p_wl12

    for spec in TASKS_CATALOG.values():
        p_txt = build_task_prompt(spec)
        assert "benchmark/" not in p_txt and "experiments/" not in p_txt

    # NO_PROXY merge + sanitized env drops host/repo vars
    assert merge_no_proxy("corp.local, localhost, 10.0.0.1") == "corp.local,localhost,10.0.0.1,127.0.0.1"
    cfg = render_isolated_config_toml()
    assert 'model = "gpt-5.4"' in cfg and 'model_reasoning_effort = "high"' in cfg
    assert "openai_base_url" not in cfg and "model_catalog_json" not in cfg
    assert 'web_search = "disabled"' in cfg
    assert "apps = false" in cfg and "memories = false" in cfg and "remote_plugin = false" in cfg
    cfg_custom = render_isolated_config_toml(
        model="gpt-6.2-astra",
        openai_base_url="http://127.0.0.1:8000/v1",
        model_catalog_json="/tmp/example-models.json",
    )
    assert 'model = "gpt-6.2-astra"' in cfg_custom
    assert 'openai_base_url = "http://127.0.0.1:8000/v1"' in cfg_custom
    assert 'model_catalog_json = "/tmp/example-models.json"' in cfg_custom

    # Refuse output_dir inside REPO_ROOT
    with pytest.raises(ValueError, match="Refusing to run benchmark task inside repository root"):
        run_and_grade_single_task(
            TASKS_CATALOG[("2pt_local", 1)],
            output_dir=REPO_ROOT / "tmp_forbidden_run",
            codex_home=None,
            fake_home=None,
            dry_run=True,
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)

        # Plugin-only marketplace staging MUST NOT contain benchmark/, experiments/, eval/, .git/
        staged = stage_plugin_only_marketplace(tmp_p / "staged_mp", repo_root=REPO_ROOT)
        assert (staged / ".agents" / "plugins" / "marketplace.json").is_file()
        assert (staged / "plugins" / "lqcd-master" / ".codex-plugin" / "plugin.json").is_file()
        for forbidden_dir in ("benchmark", "experiments", "eval", ".git", "tests"):
            assert not (staged / forbidden_dir).exists()

        # Endpoint settings resolve cleanly from user config, explicit args, or omit when unset
        user_cfg = tmp_p / "user_codex_config.toml"
        user_cfg.write_text(
            'openai_base_url = "http://127.0.0.1:8000/v1"\n'
            'model_catalog_json = "/tmp/custom-models.json"\n',
            encoding="utf-8",
        )
        old_env_base = os.environ.pop("CODEX_OPENAI_BASE_URL", None)
        old_env_cat = os.environ.pop("CODEX_MODEL_CATALOG_JSON", None)
        try:
            assert resolve_codex_endpoint_settings(user_config_path=user_cfg) == (
                "http://127.0.0.1:8000/v1",
                "/tmp/custom-models.json",
            )
            assert resolve_codex_endpoint_settings(user_config_path=tmp_p / "nonexistent.toml") == (None, None)
            assert resolve_codex_endpoint_settings(openai_base_url="", model_catalog_json="", user_config_path=user_cfg) == (
                None,
                None,
            )
        finally:
            if old_env_base is not None:
                os.environ["CODEX_OPENAI_BASE_URL"] = old_env_base
            if old_env_cat is not None:
                os.environ["CODEX_MODEL_CATALOG_JSON"] = old_env_cat

        bench_root = tmp_p / "bench"
        ch, fh = setup_isolated_codex_home(
            bench_root,
            openai_base_url="",
            model_catalog_json="",
            install_plugin=False,
        )
        assert (ch / "config.toml").exists() and (ch / "setup_manifest.json").exists()
        assert "openai_base_url" not in (ch / "config.toml").read_text(encoding="utf-8")
        assert fh.exists() and list(fh.iterdir()) == []

        # Stray pre-existing skill injected into CODEX_HOME is detected and wiped cleanly (P1 #5)!
        stray_skill = ch / "skills" / "preexisting" / "SKILL.md"
        stray_skill.parent.mkdir(parents=True, exist_ok=True)
        stray_skill.write_text("stray skill\n", encoding="utf-8")
        ch2, _ = setup_isolated_codex_home(
            bench_root,
            openai_base_url="",
            model_catalog_json="",
            install_plugin=False,
        )
        assert ch2 == ch and not stray_skill.exists()

        # P0 #1: Reused CODEX_HOME with install_plugin=True MUST fail verification if installed plugin or config registration is missing!
        import hashlib
        plug_sha = compute_plugin_tree_sha256(REPO_ROOT)
        fake_ch = tmp_p / "bare_codex_home"
        fake_mp = tmp_p / "bare_staged_mp"
        fake_ch.mkdir()
        stage_plugin_only_marketplace(fake_mp, repo_root=REPO_ROOT)
        bare_cfg_text = render_isolated_config_toml(
            model="gpt-6.2-astra",
            openai_base_url="http://127.0.0.1:8000/v1",
            model_catalog_json=None,
        )
        (fake_ch / "config.toml").write_text(bare_cfg_text, encoding="utf-8")
        bare_expected = {
            "schema_version": 3,
            "plugin_sha256": plug_sha,
            "plugin_payload_sha256": json.loads((ch / "setup_manifest.json").read_text())["plugin_payload_sha256"],
            "install_plugin": True,
            "staged_marketplace": str(fake_mp),
            "model": "gpt-6.2-astra",
            "reasoning_effort": "high",
            "openai_base_url": "http://127.0.0.1:8000/v1",
            "model_catalog_json": None,
            "isolation_model": json.loads((ch / "setup_manifest.json").read_text())["isolation_model"],
        }
        (fake_ch / "setup_manifest.json").write_text(
            json.dumps({**bare_expected, "config_toml_sha256": hashlib.sha256(bare_cfg_text.encode()).hexdigest()}),
            encoding="utf-8",
        )
        assert not _codex_home_is_clean_and_verified(fake_ch, fake_mp, bare_expected, install_plugin=True)

        # Real plugin install into an isolated bench_root (if codex CLI present): verify reuse preserves config.toml & installed plugin!
        codex_cli = Path("/opt/homebrew/bin/codex")
        if codex_cli.is_file() and os.access(codex_cli, os.X_OK):
            plug_bench = tmp_p / "plug_bench"
            pch1, _ = setup_isolated_codex_home(
                plug_bench,
                codex_bin=str(codex_cli),
                openai_base_url="",
                model_catalog_json="",
                install_plugin=True,
            )
            cfg_after_install = (pch1 / "config.toml").read_text(encoding="utf-8")
            assert '[plugins."lqcd-master@lqcd-master-marketplace"]' in cfg_after_install
            assert "enabled = true" in cfg_after_install
            # Second call reuses verified home WITHOUT overwriting config.toml or running codex again!
            pch2, _ = setup_isolated_codex_home(
                plug_bench,
                codex_bin="/usr/bin/false",
                openai_base_url="",
                model_catalog_json="",
                install_plugin=True,
            )
            assert pch2 == pch1
            assert (pch2 / "config.toml").read_text(encoding="utf-8") == cfg_after_install
            # Corrupting an installed plugin file forces rebuild (fails with codex_bin="/usr/bin/false")!
            inst_rel = json.loads((pch1 / "setup_manifest.json").read_text())["installed_plugin_relpath"]
            (pch1 / inst_rel / ".codex-plugin" / "plugin.json").write_text("{}", encoding="utf-8")
            with pytest.raises(RuntimeError, match="Failed to register"):
                setup_isolated_codex_home(
                    plug_bench,
                    codex_bin="/usr/bin/false",
                    openai_base_url="",
                    model_catalog_json="",
                    install_plugin=True,
                )

        # Sanitized env merges BOTH NO_PROXY and no_proxy before deduplicating (P2 #2)!
        san_env = build_sanitized_codex_env(
            ch,
            fh,
            base_env={
                "PATH": "/usr/bin",
                "NO_PROXY": "corp.internal",
                "no_proxy": "extra.local,corp.internal",
                "SECRET_KEY": "leaked",
            },
        )
        assert "SECRET_KEY" not in san_env
        assert san_env["NO_PROXY"] == "corp.internal,extra.local,127.0.0.1,localhost"
        assert san_env["no_proxy"] == "corp.internal,extra.local,127.0.0.1,localhost"
        assert san_env["HOME"] == str(fh.resolve())

        dry = run_and_grade_single_task(
            TASKS_CATALOG[("2pt_local", 1)],
            output_dir=tmp_p / "isolated_run",
            codex_home=ch,
            fake_home=fh,
            dry_run=True,
        )
        assert dry["status"] == "DRY_RUN"
        assert "--dangerously-bypass-hook-trust" in dry["command_preview"]
        assert "gpt-5.4" in dry["command_preview"]
        assert 'model_reasoning_effort="high"' in dry["command_preview"]
        assert 'web_search="disabled"' in dry["command_preview"]

        # Grade-only preserves failed generation provenance (never turns failed codex_ok=False into True!)
        out_dir = tmp_p / "prov_run"
        meta_d = out_dir / "meta" / "2pt_local" / "task_1"
        ws_d = out_dir / "workspaces" / "2pt_local" / "task_1" / "attempt_1"
        meta_d.mkdir(parents=True)
        ws_d.mkdir(parents=True)
        (ws_d / "main.py").write_text(
            (EXP_ROOT / "LQCD_Master_GPT_5.4/2pt_local/task_1/executor_v1/main.py").read_text(),
            encoding="utf-8",
        )
        (meta_d / "task_result.json").write_text(
            json.dumps(
                {
                    "codex_ok": False,
                    "codex_rc": -124,
                    "codex_timed_out": True,
                    "codex_wall_seconds": 600.0,
                    "task_workdir": str(ws_d),
                }
            ),
            encoding="utf-8",
        )
        regraded = run_and_grade_single_task(
            TASKS_CATALOG[("2pt_local", 1)],
            output_dir=out_dir,
            codex_home=None,
            fake_home=None,
            ref_dir=mock_references,
            grade_only=True,
        )
        assert regraded["status"] == "FAILURE"
        assert regraded["codex_ok"] is False
        assert regraded["codex_wall_seconds"] == 600.0
        assert "codex_timeout" in regraded["reason"]

        # Grade-only with NO prior task_result.json refuses to fabricate codex_ok=True
        missing_dir = tmp_p / "missing_prov"
        legacy_ws = missing_dir / "tasks" / "2pt_local" / "task_1"
        legacy_ws.mkdir(parents=True)
        (legacy_ws / "main.py").write_text("print('hi')\n", encoding="utf-8")
        regraded_missing = run_and_grade_single_task(
            TASKS_CATALOG[("2pt_local", 1)],
            output_dir=missing_dir,
            codex_home=None,
            fake_home=None,
            ref_dir=mock_references,
            grade_only=True,
        )
        assert regraded_missing["status"] == "FAILURE"
        assert regraded_missing["codex_ok"] is False
        assert "missing_generation_provenance" in regraded_missing["reason"]
        assert regraded_missing["generation_fingerprint"] == {"provenance": "missing_or_invalid"}

        # P0 #3: String "false" codex_ok MUST fail typed provenance check (never bool("false") == True)!
        str_bool_dir = tmp_p / "str_bool_prov"
        sb_meta = str_bool_dir / "meta" / "2pt_local" / "task_1"
        sb_meta.mkdir(parents=True)
        (sb_meta / "task_result.json").write_text(
            json.dumps({"codex_ok": "false", "codex_rc": 0, "codex_timed_out": False}),
            encoding="utf-8",
        )
        r_sb = run_and_grade_single_task(
            TASKS_CATALOG[("2pt_local", 1)],
            output_dir=str_bool_dir,
            codex_home=None,
            fake_home=None,
            ref_dir=mock_references,
            grade_only=True,
        )
        assert r_sb["status"] == "FAILURE" and "invalid_generation_provenance" in r_sb["reason"]

        # P0 #2 & P2 #11: --grade-only preserves original model fingerprint, detects post-generation tampering
        # (including missing-to-present submit.sh when slurm_sha256=None!), and deleting submit.sh invalidates a REAL resume hit!
        immut_dir = tmp_p / "immut_prov"
        im_meta = immut_dir / "meta" / "2pt_local" / "task_1"
        im_ws = immut_dir / "workspaces" / "2pt_local" / "task_1" / "attempt_1"
        im_meta.mkdir(parents=True)
        im_ws.mkdir(parents=True)
        spec_t1 = TASKS_CATALOG[("2pt_local", 1)]
        main_bytes = (EXP_ROOT / "LQCD_Master_GPT_5.4/2pt_local/task_1/executor_v1/main.py").read_bytes()
        slurm_bytes = b"#!/bin/bash\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=4\nmpirun -n 4 python3 main.py ~/.cache 10000\n"
        (im_ws / "main.py").write_bytes(main_bytes)
        (im_ws / "submit.sh").write_bytes(slurm_bytes)
        real_prompt_t1 = build_task_prompt(spec_t1, cfg_num="10000", time_domain="full")
        orig_gen_fp = _compute_generation_fingerprint(
            prompt=real_prompt_t1,
            model="old-model-v1",
            reasoning_effort="medium",
            cfg_num="10000",
            plugin_sha256=plug_sha,
        )
        real_grade_fp = _compute_grading_fingerprint(
            spec_t1,
            cfg_num="10000",
            time_domain="full",
            ref_dir=mock_references,
        )
        (im_meta / "task_result.json").write_text(
            json.dumps({
                "codex_ok": True,
                "codex_rc": 0,
                "codex_timed_out": False,
                "codex_wall_seconds": 123.0,
                "status": "EXACT",
                "generation_fingerprint": orig_gen_fp,
                "grading_fingerprint": real_grade_fp,
                "candidate_sha256": hashlib.sha256(main_bytes).hexdigest(),
                "slurm_sha256": hashlib.sha256(slurm_bytes).hexdigest(),
                "task_workdir": str(im_ws),
            }),
            encoding="utf-8",
        )
        regraded_ok = run_and_grade_single_task(
            spec_t1,
            output_dir=immut_dir,
            codex_home=None,
            fake_home=None,
            ref_dir=mock_references,
            model="gpt-6.2-astra",
            grade_only=True,
        )
        assert regraded_ok["status"] == "EXACT"
        assert regraded_ok["generation_fingerprint"]["model"] == "old-model-v1"
        assert regraded_ok["codex_wall_seconds"] == 123.0

        # Report attribution on --grade-only MUST derive from saved generation_fingerprint, NOT CLI args,
        # and mixed [known, unknown] reports MUST include "unknown" (never attribute all tasks to known model)!
        rep_title, rep_backbone = _derive_report_attribution(
            [regraded_ok], "gpt-6.2-astra", "high", grade_only=True
        )
        assert rep_backbone == "old-model-v1 (medium)" and "old-model-v1 (medium)" in rep_title
        assert "gpt-6.2-astra" not in rep_backbone
        mix_title, mix_backbone = _derive_report_attribution(
            [regraded_ok, regraded_missing], "gpt-6.2-astra", "high", grade_only=True
        )
        assert "mixed:" in mix_backbone and "old-model-v1 (medium)" in mix_backbone and "unknown" in mix_backbone
        assert "mixed:" in mix_title
        unk_title, unk_backbone = _derive_report_attribution(
            [regraded_missing], "gpt-6.2-astra", "high", grade_only=True
        )
        assert unk_backbone.startswith("unknown") and "gpt-6.2-astra" not in unk_title

        # Tampering main.py after generation MUST fail --grade-only with provenance_hash_mismatch!
        (im_ws / "main.py").write_text("# tampered\n", encoding="utf-8")
        regraded_tamper = run_and_grade_single_task(
            spec_t1,
            output_dir=immut_dir,
            codex_home=None,
            fake_home=None,
            ref_dir=mock_references,
            grade_only=True,
        )
        assert regraded_tamper["status"] == "FAILURE" and "provenance_hash_mismatch" in regraded_tamper["reason"]

        # P0 #2: Starting with slurm_sha256=None and adding submit.sh post-generation MUST FAIL --grade-only!
        (im_ws / "main.py").write_bytes(main_bytes)
        (im_ws / "submit.sh").write_bytes(slurm_bytes)
        null_slurm_rec = dict(regraded_ok)
        null_slurm_rec["slurm_sha256"] = None
        (im_meta / "task_result.json").write_text(json.dumps(null_slurm_rec), encoding="utf-8")
        res_added_slurm = run_and_grade_single_task(
            spec_t1,
            output_dir=immut_dir,
            codex_home=None,
            fake_home=None,
            ref_dir=mock_references,
            grade_only=True,
        )
        assert res_added_slurm["status"] == "FAILURE" and "provenance_hash_mismatch" in res_added_slurm["reason"]
        assert res_added_slurm["slurm_sha256"] is None

        # P2 #11: With matching real fingerprints & BOTH main.py and submit.sh present, resume=True is a genuine HIT
        # (never invokes codex_bin="/usr/bin/false"); deleting ONLY submit.sh turns it into a genuine MISS!
        (im_meta / "task_result.json").write_text(json.dumps(regraded_ok), encoding="utf-8")
        res_resume_hit = run_and_grade_single_task(
            spec_t1,
            output_dir=immut_dir,
            codex_home=ch,
            fake_home=fh,
            codex_bin="/usr/bin/false",
            ref_dir=mock_references,
            model="old-model-v1",
            reasoning_effort="medium",
            resume=True,
            plugin_sha256=plug_sha,
        )
        assert res_resume_hit["status"] == "EXACT" and res_resume_hit["codex_ok"] is True

        (im_ws / "submit.sh").unlink()
        res_dry_check = run_and_grade_single_task(
            spec_t1,
            output_dir=immut_dir,
            codex_home=None,
            fake_home=None,
            ref_dir=mock_references,
            grade_only=True,
        )
        assert res_dry_check["status"] == "FAILURE" and "provenance_hash_mismatch" in res_dry_check["reason"]

        (im_meta / "task_result.json").write_text(json.dumps(regraded_ok), encoding="utf-8")
        res_resume_miss = run_and_grade_single_task(
            spec_t1,
            output_dir=immut_dir,
            codex_home=ch,
            fake_home=fh,
            codex_bin="/usr/bin/false",
            ref_dir=mock_references,
            model="old-model-v1",
            reasoning_effort="medium",
            resume=True,
            plugin_sha256=plug_sha,
        )
        assert res_resume_miss["status"] == "FAILURE" and res_resume_miss["codex_ok"] is False

        # Honest MCP telemetry against REAL registered MCP tool names (success + error + interrupted started call!) (P2 #1)
        sample_jsonl = "\n".join(
            [
                json.dumps({"type": "turn.started"}),
                json.dumps(
                    {
                        "type": "item.started",
                        "item": {"id": "call_1", "type": "mcp_tool_call", "server": "lqcd_tools", "tool": "get_ensemble_preset"},
                    }
                ),
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "id": "call_1",
                            "type": "mcp_tool_call",
                            "server": "lqcd_tools",
                            "tool": "get_ensemble_preset",
                            "status": "completed",
                            "result": {"content": [{"type": "text", "text": json.dumps({"ok": True})}]},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "id": "call_2",
                            "type": "mcp_tool_call",
                            "server": "lqcd_tools",
                            "tool": "generate_meson_2pt",
                            "status": "completed",
                            "result": {"isError": True, "error": "Unknown gamma"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "item.started",
                        "item": {"id": "call_3", "type": "mcp_tool_call", "server": "lqcd_tools", "tool": "verify_lqcd_script"},
                    }
                ),
                json.dumps(
                    {
                        "type": "turn.completed",
                        "usage": {
                            "input_tokens": 1200,
                            "cached_input_tokens": 400,
                            "output_tokens": 300,
                            "reasoning_output_tokens": 150,
                        },
                    }
                ),
            ]
        )
        tel = parse_codex_jsonl(sample_jsonl)
        assert tel["turns"] == 1
        assert tel["mcp_call_count"] == 3
        assert tel["mcp_success_count"] == 1
        assert tel["mcp_failure_count"] == 1
        assert tel["mcp_interrupted_count"] == 1
        assert tel["mcp_calls_succeeded"] == ["mcp__lqcd_tools__get_ensemble_preset"]
        assert tel["mcp_calls_failed"] == ["mcp__lqcd_tools__generate_meson_2pt"]
        assert tel["mcp_calls_interrupted"] == ["mcp__lqcd_tools__verify_lqcd_script"]
        assert tel["web_search_count"] == 0
        ws_tel = parse_codex_jsonl(json.dumps({"type": "item.completed", "item": {"type": "web_search", "query": "test"}}))
        assert ws_tel["web_search_count"] == 1

        # Report separates Exact Acc. (33.3%) vs Sign-Equiv Acc. (66.7%) accurately!
        res_json, sum_md = write_summary_report(
            [
                {"category": "2pt_local", "task_id": 1, "label": "pion", "status": "EXACT", "reason": "exact_match", "max_rel_err": 0.0, "max_abs_err": 0.0, "wall_seconds": 1.0, "codex_wall_seconds": 10.0},
                {"category": "2pt_nonlocal", "task_id": 1, "label": "pion", "status": "SIGN_FLIP", "reason": "pure_sign_flip", "max_rel_err": 2.0, "max_abs_err": 1.0, "wall_seconds": 1.0, "codex_wall_seconds": 12.0},
                {"category": "3pt_baryon", "task_id": 8, "label": "lambdab_to_lambdac_b_to_c_vector", "status": "FAILURE", "reason": "numerical_mismatch", "max_rel_err": 1.75, "max_abs_err": 0.5, "wall_seconds": 2.0, "codex_wall_seconds": 20.0},
            ],
            tmp_p / "report",
            run_id="test_run",
        )
        assert res_json.exists() and sum_md.exists()
        md_txt = sum_md.read_text(encoding="utf-8")
        assert "| **Total** | | **3** | **1** | **1** | **1** | **33.3%** | **66.7%** |" in md_txt
        assert "Failure & Sign-Flip Details" in md_txt
