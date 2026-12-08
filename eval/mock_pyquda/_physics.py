"""Physically faithful 4D Lattice QCD engine for mock PyQUDA.

Implements:
- Exact DeGrand-Rossi gamma matrices gamma(0..15)
- Exact even-odd <-> lexicographic conversions
- Strict canonical ensemble gauge path validation & content-hashed real file support
- Deterministic seeded SU(3) gauge field generation
- Exact SU(3) stout, APE, and 3-level HYP smearing
- Exact path-ordered Wilson loop evaluation
- Exact gauge-covariant shift (covDev) and Wuppertal Gaussian smearing
- Exact gamma5-Hermitian 4-leaf Clover-Wilson Dirac operator (honoring anisotropy)
  and batched 12-RHS BiCGStab solver with exact float.hex() versioned cache keys
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

OPERATOR_IMPL_VERSION: str = "clover_wilson_4leaf_eo_v4"

# ---------------------------------------------------------------------------
# 1. Exact DeGrand-Rossi Gamma Algebra (Chroma / QUDA / PyQUDA convention)
# ---------------------------------------------------------------------------

I4: np.ndarray = np.eye(4, dtype=np.complex128)
G1: np.ndarray = np.array(
    [
        [0, 0, 0, 1j],
        [0, 0, 1j, 0],
        [0, -1j, 0, 0],
        [-1j, 0, 0, 0],
    ],
    dtype=np.complex128,
)
G2: np.ndarray = np.array(
    [
        [0, 0, 0, -1],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [-1, 0, 0, 0],
    ],
    dtype=np.complex128,
)
G3: np.ndarray = np.array(
    [
        [0, 0, 1j, 0],
        [0, 0, 0, -1j],
        [-1j, 0, 0, 0],
        [0, 1j, 0, 0],
    ],
    dtype=np.complex128,
)
G4: np.ndarray = np.array(
    [
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ],
    dtype=np.complex128,
)
G5: np.ndarray = G1 @ G2 @ G3 @ G4  # diag(1, 1, -1, -1)
G_MU: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] = (G1, G2, G3, G4)

_GAMMA_TABLE: List[np.ndarray] = []
for _n in range(16):
    _mat = I4.copy()
    if _n & 1:
        _mat = _mat @ G1
    if _n & 2:
        _mat = _mat @ G2
    if _n & 4:
        _mat = _mat @ G3
    if _n & 8:
        _mat = _mat @ G4
    _GAMMA_TABLE.append(_mat)

# Precompute rank-2 spin projectors: -0.5*(I - G_mu) = R_m @ L_m, -0.5*(I + G_mu) = R_p @ L_p
_PROJ_M_L: List[np.ndarray] = []
_PROJ_M_R: List[np.ndarray] = []
_PROJ_P_L: List[np.ndarray] = []
_PROJ_P_R: List[np.ndarray] = []
for _g in G_MU:
    _vals, _vecs = np.linalg.eigh(_g)
    _vm = _vecs[:, _vals < 0]
    _vp = _vecs[:, _vals > 0]
    _PROJ_M_L.append(np.ascontiguousarray(_vm.conj().T))
    _PROJ_M_R.append(np.ascontiguousarray(-_vm))
    _PROJ_P_L.append(np.ascontiguousarray(_vp.conj().T))
    _PROJ_P_R.append(np.ascontiguousarray(-_vp))

# Precompute sigma_{mu, nu} = (i/2) [G_mu, G_nu] for mu < nu
_SIGMA_MN: Dict[Tuple[int, int], np.ndarray] = {}
for _mu in range(4):
    for _nu in range(_mu + 1, 4):
        _SIGMA_MN[(_mu, _nu)] = 0.5j * (G_MU[_mu] @ G_MU[_nu] - G_MU[_nu] @ G_MU[_mu])


def gamma_matrix(n: int) -> np.ndarray:
    """Return exact 4x4 DeGrand-Rossi gamma matrix for bitmask n in 0..15."""
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or int(n) < 0 or int(n) > 15:
        raise ValueError(f"Gamma index must be an integer in 0..15, got {n!r}")
    return _GAMMA_TABLE[int(n)].copy()


# ---------------------------------------------------------------------------
# 2. Even-Odd <-> Lexicographic Lattice Layout Conversions
# ---------------------------------------------------------------------------

def lexico_from_eo(data: np.ndarray, tzyx_start: int = 0) -> np.ndarray:
    """Convert even-odd layout (..., 2, Lt, Lz, Ly, Lx//2, ...) to (..., Lt, Lz, Ly, Lx, ...)."""
    lead = data.shape[:tzyx_start]
    w, lt, lz, ly, lx_half = data.shape[tzyx_start : tzyx_start + 5]
    if w != 2:
        raise ValueError(f"Expected parity axis of size 2, got {w}")
    trail = data.shape[tzyx_start + 5 :]
    lx = lx_half * 2

    out = np.empty(lead + (lt, lz, ly, lx) + trail, dtype=data.dtype)
    t_idx = np.arange(lt)[:, None, None]
    z_idx = np.arange(lz)[None, :, None]
    y_idx = np.arange(ly)[None, None, :]
    p = (t_idx + z_idx + y_idx) & 1

    L = int(np.prod(lead)) if lead else 1
    T = int(np.prod(trail)) if trail else 1
    src = data.reshape(L, 2, lt, lz, ly, lx_half, T)
    dst = out.reshape(L, lt, lz, ly, lx, T)

    even_p = p == 0
    odd_p = ~even_p
    dst[:, even_p, 0::2, :] = src[:, 0, even_p, :, :]
    dst[:, even_p, 1::2, :] = src[:, 1, even_p, :, :]
    dst[:, odd_p, 0::2, :] = src[:, 1, odd_p, :, :]
    dst[:, odd_p, 1::2, :] = src[:, 0, odd_p, :, :]
    return out


def eo_from_lexico(data: np.ndarray, tzyx_start: int = 0) -> np.ndarray:
    """Convert lexicographic layout (..., Lt, Lz, Ly, Lx, ...) to (..., 2, Lt, Lz, Ly, Lx//2, ...)."""
    lead = data.shape[:tzyx_start]
    lt, lz, ly, lx = data.shape[tzyx_start : tzyx_start + 4]
    if lx % 2 != 0:
        raise ValueError(f"Lx must be even for even-odd layout, got {lx}")
    trail = data.shape[tzyx_start + 4 :]
    lx_half = lx // 2

    out = np.empty(lead + (2, lt, lz, ly, lx_half) + trail, dtype=data.dtype)
    t_idx = np.arange(lt)[:, None, None]
    z_idx = np.arange(lz)[None, :, None]
    y_idx = np.arange(ly)[None, None, :]
    p = (t_idx + z_idx + y_idx) & 1

    L = int(np.prod(lead)) if lead else 1
    T = int(np.prod(trail)) if trail else 1
    src = data.reshape(L, lt, lz, ly, lx, T)
    dst = out.reshape(L, 2, lt, lz, ly, lx_half, T)

    even_p = p == 0
    odd_p = ~even_p
    dst[:, 0, even_p, :, :] = src[:, even_p, 0::2, :]
    dst[:, 1, even_p, :, :] = src[:, even_p, 1::2, :]
    dst[:, 1, odd_p, :, :] = src[:, odd_p, 0::2, :]
    dst[:, 0, odd_p, :, :] = src[:, odd_p, 1::2, :]
    return out


# ---------------------------------------------------------------------------
# 3. Strict Authorized Ensemble Gauge Paths & Deterministic SU(3) Generation
# ---------------------------------------------------------------------------

# Require exact canonical cluster directory + filename (NOT basename anywhere!)
_AUTHORIZED_QIO_PATTERNS = (
    # C24P29 official benchmark ensemble
    re.compile(
        r"^/public/share/weiwang/clqcd/beta6\.20_mu-0\.2770_ms-0\.2400_L24x72/"
        r"Configurations/Original/beta6\.20_mu-0\.2770_ms-0\.2400_L24x72_cfg_(\d+)\.lime$"
    ),
    # F32P30
    re.compile(
        r"^/public/home/tangmen/work_pyquda/LQCD_skills_test/ens/"
        r"beta6\.41_mu-0\.2295_ms-0\.2050_L32x96_cfg_(\d+)_hyp0_gfixed3$"
    ),
    # G36P29
    re.compile(
        r"^/public/share/weiwang/clqcd/beta6\.498_mu-0\.2150_ms-0\.1926_L36x108/"
        r"Configurations/Original/s1\.0_cfg_(\d+)\.lime$"
    ),
    # H48P32
    re.compile(
        r"^/public/share/weiwang/clqcd/beta6\.72_mu-0\.1850_ms-0\.1700_L48x144/"
        r"Configurations/Original/beta6\.72_mu-0\.1850_ms-0\.1700_L48x144_cfg_(\d+)\.lime$"
    ),
    # C48P14
    re.compile(
        r"^/public/share/weiwang/clqcd/beta6\.20_mu-0\.2825_ms-0\.2310_L48x96/"
        r"Configurations/Original/beta6\.20_mu-0\.2825_ms-0\.2310_L48x96_cfg_(\d+)\.lime$"
    ),
    # C32P23
    re.compile(
        r"^/public/share/weiwang/clqcd/beta6\.20_mu-0\.2790_ms-0\.2400_L32x64/"
        r"Configurations/Original/beta6\.20_mu-0\.2790_ms-0\.2400_L32x64_cfg_(\d+)\.lime$"
    ),
    # F32P21
    re.compile(
        r"^/public/share/weiwang/clqcd/beta6\.41_mu-0\.2320_ms-0\.2050_L32x64/"
        r"Configurations/Original_new/beta6\.41_mu-0\.2320_ms-0\.2050_L32x64_cfg_(\d+)\.lime$"
    ),
)

GAUGE_SIGMA_A: float = 0.34
DEFAULT_MASS_SHIFT: float = 0.0
BENCHMARK_C24P29_MASS_SHIFT: float = 0.35
WILSON_MASS_SHIFT: float = DEFAULT_MASS_SHIFT  # Default 0.0 for exact operator fidelity
LIME_MAGIC: bytes = b"\x45\x67\x89\xab"


def get_configured_mass_shift() -> float:
    """Return configured bare mass shift (default 0.0; explicit 0.35 in C24P29 benchmark mode)."""
    raw = os.environ.get("MOCK_PYQUDA_MASS_SHIFT", "").strip()
    if not raw:
        return DEFAULT_MASS_SHIFT
    return float(raw)


def _real_isfile(path: str) -> bool:
    """Invoke the unpatched os.path.isfile primitive (never fooled by virtual-lime hook)."""
    orig = getattr(os.path.isfile, "__wrapped__", os.path.isfile)
    return bool(orig(path))


def is_virtual_lime_enabled() -> bool:
    """Return True unless MOCK_PYQUDA_VIRTUAL_LIME is explicitly disabled ('0', 'false', 'no')."""
    val = os.environ.get("MOCK_PYQUDA_VIRTUAL_LIME", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def _normalize_gauge_path(path: object) -> str:
    return os.path.normpath(os.fspath(path))


def is_valid_virtual_gauge_path(path: object) -> bool:
    """Return True iff `path` exactly matches an authorized cluster ensemble gauge path."""
    if not isinstance(path, (str, os.PathLike)):
        return False
    norm = _normalize_gauge_path(path)
    return any(pat.match(norm) for pat in _AUTHORIZED_QIO_PATTERNS)


def parse_qio_gauge_seed(path: object) -> int:
    """Validate Chroma QIO gauge path (real LIME file FIRST, then virtual fallback if enabled)."""
    norm = _normalize_gauge_path(path)
    # 1. Always check real filesystem FIRST via unpatched isfile so real payloads override virtual seeds!
    if _real_isfile(norm):
        raw = Path(norm).read_bytes()
        if len(raw) < 4 or raw[:4] != LIME_MAGIC:
            raise ValueError(
                f"File {norm!r} is not a valid Chroma QIO / LIME gauge file (missing LIME magic 0x456789ab)"
            )
        h = hashlib.sha256(raw).digest()
        return int.from_bytes(h[:8], "little")

    # 2. Virtual fallback ONLY when virtual mode is enabled and path matches an authorized pattern
    if is_virtual_lime_enabled():
        for idx, pat in enumerate(_AUTHORIZED_QIO_PATTERNS):
            m = pat.match(norm)
            if m:
                cfg = int(m.group(1))
                return cfg * 1000003 + idx * 97 + 24242472

    raise FileNotFoundError(
        f"Chroma QIO gauge file not found and virtual fallback unavailable/unauthorized: {path}"
    )


def project_su3(mat: np.ndarray, fallback: Optional[np.ndarray] = None) -> np.ndarray:
    """Left/right gauge-equivariant polar/SVD projection onto exact SU(3) (U^dag U = I, det U = 1).

    - Uses a consistent negative-real-axis phase convention (`Im(det) ~ 0, Re(det) < 0 -> +pi`)
      so `det(P) = -1 ± i0` never jumps across Z_3 branches under gauge transformations.
    - For singular or rank-deficient inputs (`s_min <= 1e-12 * max(s_max, 1)`), falls back to
      the gauge-covariant reference link `fallback` (e.g. `U_orig`) when supplied, else `I3`.
    """
    arr = np.asarray(mat, dtype=np.complex128)
    u, s, vh = np.linalg.svd(arr)
    p = np.matmul(u, vh)
    det = np.linalg.det(p)
    s_max = s[..., 0]
    s_min = s[..., -1]
    singular = (s_max <= 1e-12) | (s_min <= 1e-12 * np.maximum(s_max, 1.0))
    bad = singular | (np.abs(det) < 1e-30) | (~np.isfinite(det))
    safe_det = np.where(bad, 1.0 + 0.0j, det)
    # Snap tiny imaginary noise along negative real axis to +pi to prevent Z_3 branch-cut jumps
    near_neg_real = (safe_det.real < 0.0) & (np.abs(safe_det.imag) < 1e-12)
    ang = np.where(near_neg_real, np.pi, np.angle(safe_det))
    phase = np.exp((-1j / 3.0) * ang)
    out = p * phase[..., None, None]
    if np.any(bad):
        fb = np.asarray(fallback, dtype=np.complex128) if fallback is not None else np.eye(3, dtype=np.complex128)
        out = np.where(bad[..., None, None], fb, out)
    return out


def _expm_antiherm_su3(X: np.ndarray) -> np.ndarray:
    """Vectorized exp(X) for traceless anti-Hermitian (..., 3, 3) matrices X, projected to SU(3)."""
    I3 = np.eye(3, dtype=np.complex128)
    norm_max = float(np.max(np.abs(X)))
    n_sq = 0
    scale = 1.0
    while norm_max * scale > 0.25 and n_sq < 8:
        scale *= 0.5
        n_sq += 1
    Xs = X * scale
    res = np.broadcast_to(I3, Xs.shape).copy()
    term = res.copy()
    for k in range(1, 13):
        term = np.matmul(term, Xs) / float(k)
        res += term
    for _ in range(n_sq):
        res = np.matmul(res, res)
    return project_su3(res)


def generate_su3_gauge_lexico(
    dims_xyzt: Sequence[int], seed: int, sigma_a: float = GAUGE_SIGMA_A
) -> np.ndarray:
    """Generate deterministic SU(3) gauge field of shape (4, Lt, Lz, Ly, Lx, 3, 3)."""
    lx, ly, lz, lt = [int(v) for v in dims_xyzt]
    rng = np.random.default_rng(seed)
    A = rng.normal(0.0, sigma_a, (4, lt, lz, ly, lx, 3, 3)) + 1j * rng.normal(
        0.0, sigma_a, (4, lt, lz, ly, lx, 3, 3)
    )
    H = 0.5 * (A - np.swapaxes(A.conj(), -1, -2))
    tr = np.trace(H, axis1=-2, axis2=-1)[..., None, None] / 3.0
    H = H - tr * np.eye(3, dtype=np.complex128)
    return _expm_antiherm_su3(H)


# ---------------------------------------------------------------------------
# 4. Exact SU(3) Stout, APE, and 3-Level HYP Smearing
# ---------------------------------------------------------------------------

def _shift_lexico(arr: np.ndarray, step: int, mu: int) -> np.ndarray:
    """Shift a (Lt, Lz, Ly, Lx, ...) field by `step` along mu in {0:x, 1:y, 2:z, 3:t}."""
    axis = 3 - mu
    return np.roll(arr, -step, axis=axis)


def _staple_pair(U_mu: np.ndarray, U_nu: np.ndarray, mu: int, nu: int) -> np.ndarray:
    """Forward + backward staple for direction `mu` in orthogonal direction `nu`."""
    Umu_pnu = _shift_lexico(U_mu, 1, nu)
    Unu_pmu_dag = np.swapaxes(_shift_lexico(U_nu, 1, mu).conj(), -1, -2)
    fwd = U_nu @ Umu_pnu @ Unu_pmu_dag

    Unu_mnu = _shift_lexico(U_nu, -1, nu)
    Umu_mnu = _shift_lexico(U_mu, -1, nu)
    Unu_mnu_pmu = _shift_lexico(Unu_mnu, 1, mu)
    bwd = np.swapaxes(Unu_mnu.conj(), -1, -2) @ Umu_mnu @ Unu_mnu_pmu
    return fwd + bwd


def stout_smear_lexico(
    U: np.ndarray, n_steps: int, rho: float, dir_ignore: int = 4
) -> np.ndarray:
    """Exact Morningstar-Peardon SU(3) stout smearing on (4, Lt, Lz, Ly, Lx, 3, 3)."""
    cur = U.copy()
    active_dirs = [d for d in range(4) if d != dir_ignore]
    I3 = np.eye(3, dtype=np.complex128)
    for _ in range(int(n_steps)):
        nxt = cur.copy()
        for mu in active_dirs:
            C = np.zeros_like(cur[mu])
            Umu = cur[mu]
            for nu in active_dirs:
                if nu == mu:
                    continue
                C += float(rho) * _staple_pair(Umu, cur[nu], mu, nu)
            Omega = C @ np.swapaxes(Umu.conj(), -1, -2)
            diff = Omega - np.swapaxes(Omega.conj(), -1, -2)
            tr = np.trace(diff, axis1=-2, axis2=-1)[..., None, None] / 3.0
            iQ = 0.5 * (diff - tr * I3)
            nxt[mu] = _expm_antiherm_su3(iQ) @ Umu
        cur = nxt
    return cur


def ape_smear_lexico(
    U: np.ndarray, n_steps: int, alpha: float, dir_ignore: int = 4
) -> np.ndarray:
    """Exact SU(3)-projected APE smearing: Proj_SU3[(1 - alpha) U_mu + (alpha / (2*(d-1))) sum staples]."""
    cur = U.copy()
    active_dirs = [d for d in range(4) if d != dir_ignore]
    n_staple_links = max(1, 2 * (len(active_dirs) - 1))
    a = float(alpha)
    for _ in range(int(n_steps)):
        nxt = cur.copy()
        for mu in active_dirs:
            S = np.zeros_like(cur[mu])
            for nu in active_dirs:
                if nu == mu:
                    continue
                S += _staple_pair(cur[mu], cur[nu], mu, nu)
            nxt[mu] = project_su3((1.0 - a) * cur[mu] + (a / float(n_staple_links)) * S, fallback=cur[mu])
        cur = nxt
    return cur


def hyp_smear_lexico(
    U: np.ndarray,
    n_steps: int,
    alpha1: float,
    alpha2: float,
    alpha3: float,
    dir_ignore: int = 4,
) -> np.ndarray:
    """Genuine 3-level Hasenfratz-Knechtli HYP smearing honoring (alpha1, alpha2, alpha3)."""
    cur = U.copy()
    active_dirs = [d for d in range(4) if d != dir_ignore]
    if len(active_dirs) < 3:
        raise ValueError(f"HYP smearing requires at least 3 active directions, got {active_dirs}")
    a1, a2, a3 = float(alpha1), float(alpha2), float(alpha3)

    for _ in range(int(n_steps)):
        # Level 1 (alpha3): Vbar[mu, nu_excluded, rho_excluded] smeared in remaining orthogonal dir(s)
        vbar: Dict[Tuple[int, int, int], np.ndarray] = {}
        if len(active_dirs) == 4:
            for mu in active_dirs:
                for nu in active_dirs:
                    if nu == mu:
                        continue
                    for rho in active_dirs:
                        if rho == mu or rho == nu:
                            continue
                        key = (mu, min(nu, rho), max(nu, rho))
                        if key in vbar:
                            continue
                        orth = [s for s in active_dirs if s not in (mu, nu, rho)]
                        S = np.zeros_like(cur[mu])
                        for sig in orth:
                            S += _staple_pair(cur[mu], cur[sig], mu, sig)
                        vbar[key] = project_su3((1.0 - a3) * cur[mu] + (a3 / (2.0 * len(orth))) * S, fallback=cur[mu])
        else:
            # 3D HYP: level 1 has no 4th orthogonal direction -> starts from cur[mu]
            for mu in active_dirs:
                for nu in active_dirs:
                    if nu == mu:
                        continue
                    vbar[(mu, nu, nu)] = cur[mu]

        # Level 2 (alpha2): Vtilde[mu, nu_excluded] built from level-1 decorated links
        vtilde: Dict[Tuple[int, int], np.ndarray] = {}
        for mu in active_dirs:
            for nu in active_dirs:
                if nu == mu:
                    continue
                orth = [r for r in active_dirs if r not in (mu, nu)]
                S = np.zeros_like(cur[mu])
                for rho in orth:
                    k_mu = (mu, min(nu, rho), max(nu, rho)) if len(active_dirs) == 4 else (mu, nu, nu)
                    k_rho = (rho, min(mu, nu), max(mu, nu)) if len(active_dirs) == 4 else (rho, mu, mu)
                    S += _staple_pair(vbar[k_mu], vbar[k_rho], mu, rho)
                vtilde[(mu, nu)] = project_su3((1.0 - a2) * cur[mu] + (a2 / (2.0 * len(orth))) * S, fallback=cur[mu])

        # Level 3 (alpha1): final links built from level-2 decorated links
        nxt = cur.copy()
        for mu in active_dirs:
            orth = [nu for nu in active_dirs if nu != mu]
            S = np.zeros_like(cur[mu])
            for nu in orth:
                S += _staple_pair(vtilde[(mu, nu)], vtilde[(nu, mu)], mu, nu)
            nxt[mu] = project_su3((1.0 - a1) * cur[mu] + (a1 / (2.0 * len(orth))) * S, fallback=cur[mu])
        cur = nxt
    return cur


# ---------------------------------------------------------------------------
# 5. Exact Path-Ordered Wilson Loop & Plaquette
# ---------------------------------------------------------------------------

def compute_wilson_loop_lexico(
    U: np.ndarray, path: Sequence[int]
) -> np.ndarray:
    """Compute exact path-ordered product of SU(3) links along `path` at every site."""
    _, lt, lz, ly, lx, _, _ = U.shape
    W = np.broadcast_to(np.eye(3, dtype=np.complex128), (lt, lz, ly, lx, 3, 3)).copy()
    offset = [0, 0, 0, 0]  # [dx, dy, dz, dt]
    for step in path:
        s = int(step)
        if 0 <= s < 4:
            mu = s
            link = U[mu]
            for d in range(4):
                if offset[d] != 0:
                    link = _shift_lexico(link, offset[d], d)
            W = W @ link
            offset[mu] += 1
        elif 4 <= s < 8:
            mu = s - 4
            offset[mu] -= 1
            link = np.swapaxes(U[mu].conj(), -1, -2)
            for d in range(4):
                if offset[d] != 0:
                    link = _shift_lexico(link, offset[d], d)
            W = W @ link
        else:
            raise ValueError(f"Invalid gauge path direction {step!r}; expected 0..7 (X,Y,Z,T,-X,-Y,-Z,-T)")
    return W


def compute_plaquette(U: np.ndarray) -> Tuple[float, float, float]:
    """Return (all, spatial, temporal) average plaquette <Re Tr P> / 3."""
    spatial_vals = []
    temporal_vals = []
    for mu in range(4):
        for nu in range(mu + 1, 4):
            P = compute_wilson_loop_lexico(U, [mu, nu, mu + 4, nu + 4])
            val = float(np.mean(np.trace(P, axis1=-2, axis2=-1).real) / 3.0)
            if nu == 3:
                temporal_vals.append(val)
            else:
                spatial_vals.append(val)
    sp = float(np.mean(spatial_vals))
    tp = float(np.mean(temporal_vals))
    return (0.5 * (sp + tp), sp, tp)


# ---------------------------------------------------------------------------
# 6. Covariant Shift (covDev) & Wuppertal Gaussian Smearing
# ---------------------------------------------------------------------------

def cov_dev_fermion_lexico(
    U_lexico: np.ndarray, fermion_lexico: np.ndarray, covdev_mu: int
) -> np.ndarray:
    """Apply covariant shift psi'(x) = U_mu(x) psi(x + mu) (0..3) or U_mu^dag(x-mu) psi(x-mu) (4..7)."""
    d = int(covdev_mu)
    if 0 <= d < 4:
        mu = d
        shifted = _shift_lexico(fermion_lexico, 1, mu)
        return np.einsum("tzyxab,tzyxsb->tzyxsa", U_lexico[mu], shifted)
    elif 4 <= d < 8:
        mu = d - 4
        shifted = _shift_lexico(fermion_lexico, -1, mu)
        u_bwd_dag = np.swapaxes(_shift_lexico(U_lexico[mu], -1, mu).conj(), -1, -2)
        return np.einsum("tzyxab,tzyxsb->tzyxsa", u_bwd_dag, shifted)
    else:
        raise ValueError(f"Invalid covDev direction {covdev_mu!r}; expected 0..7")


def gaussian_smear_lexico(
    U_lexico: np.ndarray, field_lexico: np.ndarray, rho: float, n_steps: int
) -> np.ndarray:
    """Apply 3D gauge-covariant Wuppertal/Gaussian smearing to a fermion or propagator."""
    if int(n_steps) <= 0 or float(rho) == 0.0:
        return field_lexico.copy()

    alpha = (float(rho) ** 2) / (4.0 * float(n_steps))
    norm = 1.0 / (1.0 + 6.0 * alpha)
    is_prop = field_lexico.ndim == 8

    cur = field_lexico.copy()
    for _ in range(int(n_steps)):
        lap = np.zeros_like(cur)
        for mu in (0, 1, 2):
            u_fwd = U_lexico[mu]
            u_bwd_dag = np.swapaxes(_shift_lexico(U_lexico[mu], -1, mu).conj(), -1, -2)
            fwd = _shift_lexico(cur, 1, mu)
            bwd = _shift_lexico(cur, -1, mu)
            if is_prop:
                lap += np.einsum("tzyxab,tzyxmnbc->tzyxmnac", u_fwd, fwd)
                lap += np.einsum("tzyxab,tzyxmnbc->tzyxmnac", u_bwd_dag, bwd)
            else:
                lap += np.einsum("tzyxab,tzyxsb->tzyxsa", u_fwd, fwd)
                lap += np.einsum("tzyxab,tzyxsb->tzyxsa", u_bwd_dag, bwd)
        cur = norm * (cur + alpha * lap)
    return cur


# ---------------------------------------------------------------------------
# 7. Exact gamma5-Hermitian 4-Leaf Clover-Wilson Dirac Operator & BiCGStab Solver
# ---------------------------------------------------------------------------

def _hash_solve_key(
    U_lexico: np.ndarray,
    mass: float,
    tol: float,
    maxiter: int,
    xi_0: float,
    csw_t: float,
    csw_r: float,
    t_boundary: int,
    anisotropy: float,
    source_lexico: np.ndarray,
    mass_shift: Optional[float] = None,
) -> str:
    """Collision-free cache key using exact float.hex() representations, mass_shift, and operator version."""
    m_shift = get_configured_mass_shift() if mass_shift is None else float(mass_shift)
    h = hashlib.sha256()
    meta = (
        f"{OPERATOR_IMPL_VERSION}|shape={U_lexico.shape}|"
        f"m={float(mass).hex()}|mshift={float(m_shift).hex()}|tol={float(tol).hex()}|maxiter={int(maxiter)}|"
        f"xi0={float(xi_0).hex()}|cswt={float(csw_t).hex()}|cswr={float(csw_r).hex()}|"
        f"tbc={int(t_boundary)}|aniso={float(anisotropy).hex()}"
    )
    h.update(meta.encode("utf-8"))
    h.update(np.ascontiguousarray(U_lexico).view(np.uint8))
    h.update(np.ascontiguousarray(source_lexico).view(np.uint8))
    return h.hexdigest()


def _clover_leaf_field_strength(U_bc: np.ndarray, mu: int, nu: int) -> np.ndarray:
    """Compute exact 4-leaf Hermitian clover field strength F_{mu,nu} = (Q - Q^dag) / (8i)."""
    Umu = U_bc[mu]
    Unu = U_bc[nu]
    Umu_dag = np.swapaxes(Umu.conj(), -1, -2)
    Unu_dag = np.swapaxes(Unu.conj(), -1, -2)

    # Leaf 1 (+mu, +nu): U_mu(x) U_nu(x+mu) U_mu^dag(x+nu) U_nu^dag(x)
    P1 = Umu @ _shift_lexico(Unu, 1, mu) @ _shift_lexico(Umu_dag, 1, nu) @ Unu_dag
    # Leaf 2 (+nu, -mu): U_nu(x) U_mu^dag(x-mu+nu) U_nu^dag(x-mu) U_mu(x-mu)
    Umu_mmu = _shift_lexico(Umu, -1, mu)
    Unu_mmu_dag = _shift_lexico(Unu_dag, -1, mu)
    Umu_mmu_pnu_dag = _shift_lexico(Umu_dag, -1, mu)
    Umu_mmu_pnu_dag = _shift_lexico(Umu_mmu_pnu_dag, 1, nu)
    P2 = Unu @ Umu_mmu_pnu_dag @ Unu_mmu_dag @ Umu_mmu
    # Leaf 3 (-mu, -nu): U_mu^dag(x-mu) U_nu^dag(x-mu-nu) U_mu(x-mu-nu) U_nu(x-nu)
    Umu_mmu_dag = _shift_lexico(Umu_dag, -1, mu)
    Unu_mnu = _shift_lexico(Unu, -1, nu)
    Unu_mmu_mnu_dag = _shift_lexico(_shift_lexico(Unu_dag, -1, mu), -1, nu)
    Umu_mmu_mnu = _shift_lexico(_shift_lexico(Umu, -1, mu), -1, nu)
    P3 = Umu_mmu_dag @ Unu_mmu_mnu_dag @ Umu_mmu_mnu @ Unu_mnu
    # Leaf 4 (-nu, +mu): U_nu^dag(x-nu) U_mu(x-nu) U_nu(x+mu-nu) U_mu^dag(x)
    Unu_mnu_dag = _shift_lexico(Unu_dag, -1, nu)
    Umu_mnu = _shift_lexico(Umu, -1, nu)
    Unu_pmu_mnu = _shift_lexico(_shift_lexico(Unu, 1, mu), -1, nu)
    P4 = Unu_mnu_dag @ Umu_mnu @ Unu_pmu_mnu @ Umu_dag

    Q = P1 + P2 + P3 + P4
    return (Q - np.swapaxes(Q.conj(), -1, -2)) / 8.0j


def _validate_cached_solve_payload(
    cached: Any,
    expected_shape: Tuple[int, ...],
    tol: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    """Strictly validate cached NPZ arrays before accepting a solve cache hit."""
    required_keys = ("prop", "true_res", "iters", "converged")
    if not all(k in cached.files for k in required_keys):
        return None
    prop = np.array(cached["prop"])
    true_res = np.array(cached["true_res"])
    iters_arr = np.array(cached["iters"])
    conv_arr = np.array(cached["converged"])

    if prop.shape != expected_shape or not np.issubdtype(prop.dtype, np.complexfloating):
        return None
    if not np.all(np.isfinite(prop)):
        return None
    if true_res.shape != (12,) or not np.issubdtype(true_res.dtype, np.floating):
        return None
    if not np.all(np.isfinite(true_res)) or bool(np.any(true_res < 0.0)):
        return None
    if iters_arr.shape != (1,) or not np.issubdtype(iters_arr.dtype, np.integer):
        return None
    iters_val = int(iters_arr[0])
    if iters_val < 0:
        return None
    if conv_arr.shape != (1,) or not np.issubdtype(conv_arr.dtype, np.bool_) or not bool(conv_arr[0]):
        return None
    if float(np.max(true_res)) > float(tol):
        return None
    return prop.astype(np.complex128, copy=False), true_res.astype(np.float64, copy=False), iters_val


def solve_clover_dirac(
    U_lexico: np.ndarray,
    source_lexico: np.ndarray,
    mass: float,
    tol: float,
    maxiter: int,
    xi_0: float = 1.0,
    csw_t: float = 0.0,
    csw_r: float = 0.0,
    t_boundary: int = -1,
    anisotropy: float = 1.0,
    cache_dir: Optional[Path] = None,
    cache_ro_dir: Optional[Path] = None,
    mass_shift: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Solve D[U; mass, csw, xi_0, anisotropy, t_boundary, mass_shift] * S = source_lexico via batched 12-RHS BiCGStab."""
    max_it = int(maxiter)
    if max_it < 0:
        raise ValueError(f"maxiter must be non-negative, got {maxiter!r}")
    m_shift = get_configured_mass_shift() if mass_shift is None else float(mass_shift)

    key: Optional[str] = None
    if max_it > 0 and (cache_dir is not None or cache_ro_dir is not None):
        key = _hash_solve_key(
            U_lexico,
            float(mass),
            float(tol),
            max_it,
            float(xi_0),
            float(csw_t),
            float(csw_r),
            int(t_boundary),
            float(anisotropy),
            source_lexico,
            mass_shift=m_shift,
        )
        for lookup_dir in (cache_dir, cache_ro_dir):
            if lookup_dir is None:
                continue
            cpath = lookup_dir / f"solve_{key}.npz"
            if cpath.exists():
                try:
                    with np.load(cpath, allow_pickle=False) as cached:
                        validated = _validate_cached_solve_payload(
                            cached, tuple(source_lexico.shape), float(tol)
                        )
                        if validated is not None:
                            return validated
                except Exception:
                    pass

    _, lt, lz, ly, lx, _, _ = U_lexico.shape
    V = lt * lz * ly * lx
    xi = float(xi_0) if float(xi_0) != 0.0 else 1.0
    aniso = float(anisotropy) if float(anisotropy) != 0.0 else 1.0
    xi_eff = xi * aniso
    m_eff = float(mass) + m_shift

    U_bc = U_lexico.copy()
    if int(t_boundary) == -1:
        U_bc[3, -1] *= -1.0

    diag_mass = (3.0 / xi_eff + 1.0 + m_eff) * np.eye(12, dtype=np.complex128)
    A_diag = np.broadcast_to(diag_mass, (V, 12, 12)).copy()

    if float(csw_t) != 0.0 or float(csw_r) != 0.0:
        clover = np.zeros((lt, lz, ly, lx, 4, 3, 4, 3), dtype=np.complex128)
        for mu in range(4):
            for nu in range(mu + 1, 4):
                c_coeff = float(csw_t) if nu == 3 else float(csw_r)
                if c_coeff == 0.0:
                    continue
                F = _clover_leaf_field_strength(U_bc, mu, nu)
                sig = _SIGMA_MN[(mu, nu)]
                clover += (
                    (-0.25 * c_coeff)
                    * sig[None, None, None, None, :, None, :, None]
                    * F[:, :, :, :, None, :, None, :]
                )
        A_diag += clover.reshape(V, 12, 12)

    b_raw = np.ascontiguousarray(
        source_lexico.transpose(0, 1, 2, 3, 4, 6, 5, 7).reshape(V, 12, 12),
        dtype=np.complex128,
    )

    def _dot12_v(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.sum(u.conj() * v, axis=(0, 1))

    # Scale-safe per-RHS normalization so tiny (e.g. 1e-165) or huge RHS never underflow/overflow!
    b_scale = np.max(np.abs(b_raw), axis=(0, 1))
    active = b_scale > 0.0
    safe_bscale = np.where(active, b_scale, 1.0)

    if not np.any(active):
        prop_lex = np.zeros_like(source_lexico, dtype=np.complex128)
        return prop_lex, np.zeros(12, dtype=np.float64), 0

    if max_it == 0:
        prop_lex = np.zeros_like(source_lexico, dtype=np.complex128)
        return prop_lex, np.where(active, 1.0, 0.0).astype(np.float64), 0

    b = np.ascontiguousarray(b_raw / safe_bscale[None, None, :], dtype=np.complex128)
    bnorm = np.sqrt(_dot12_v(b, b).real)
    safe_bnorm = np.where(active, bnorm, 1.0)

    tol_f = float(tol)
    iters = 0

    # Fast exact Even-Odd Schur-complement preconditioned BiCGStab on bipartite lattices
    # (mathematically identical solution D * x = b, ~3.3x faster with spin-contiguous half-spinors).
    if (lt % 2 == 0) and (lz % 2 == 0) and (ly % 2 == 0) and (lx % 2 == 0):
        tt, zz, yy, xx = np.meshgrid(
            np.arange(lt), np.arange(lz), np.arange(ly), np.arange(lx), indexing="ij"
        )
        par = ((tt + zz + yy + xx) & 1).ravel()
        even_sites = np.flatnonzero(par == 0)
        odd_sites = np.flatnonzero(par == 1)
        Vh = len(even_sites)
        half_pos = np.empty(V, dtype=np.int32)
        half_pos[even_sites] = np.arange(Vh, dtype=np.int32)
        half_pos[odd_sites] = np.arange(Vh, dtype=np.int32)

        idx = np.arange(V, dtype=np.int32).reshape(lt, lz, ly, lx)
        fwd_all = [np.roll(idx, -1, axis=3 - mu).ravel() for mu in range(4)]
        bwd_all = [np.roll(idx, 1, axis=3 - mu).ravel() for mu in range(4)]

        fwd_eo = [half_pos[fwd_all[mu][even_sites]] for mu in range(4)]
        bwd_eo = [half_pos[bwd_all[mu][even_sites]] for mu in range(4)]
        fwd_oe = [half_pos[fwd_all[mu][odd_sites]] for mu in range(4)]
        bwd_oe = [half_pos[bwd_all[mu][odd_sites]] for mu in range(4)]

        hop_scale = [-0.5 / xi_eff, -0.5 / xi_eff, -0.5 / xi_eff, -0.5]
        U_fwd_full = [hop_scale[mu] * U_bc[mu].reshape(V, 3, 3) for mu in range(4)]
        U_bwd_full = [
            hop_scale[mu]
            * np.roll(np.swapaxes(U_bc[mu].conj(), -1, -2), 1, axis=3 - mu).reshape(V, 3, 3)
            for mu in range(4)
        ]
        Uf_e = [np.ascontiguousarray(U_fwd_full[mu][even_sites]) for mu in range(4)]
        Ub_e = [np.ascontiguousarray(U_bwd_full[mu][even_sites]) for mu in range(4)]
        Uf_o = [np.ascontiguousarray(U_fwd_full[mu][odd_sites]) for mu in range(4)]
        Ub_o = [np.ascontiguousarray(U_bwd_full[mu][odd_sites]) for mu in range(4)]

        A_ee = np.ascontiguousarray(A_diag[even_sites])
        A_oo = np.ascontiguousarray(A_diag[odd_sites])
        A_ee_inv = np.ascontiguousarray(np.linalg.inv(A_ee))
        A_oo_inv = np.ascontiguousarray(np.linalg.inv(A_oo))

        q0 = np.empty((Vh, 3, 12), dtype=np.complex128)
        q1 = np.empty((Vh, 3, 12), dtype=np.complex128)
        g0 = np.empty((Vh, 3, 12), dtype=np.complex128)
        g1 = np.empty((Vh, 3, 12), dtype=np.complex128)
        c0 = np.empty((Vh, 3, 12), dtype=np.complex128)
        c1 = np.empty((Vh, 3, 12), dtype=np.complex128)
        tmp = np.empty((Vh, 3, 12), dtype=np.complex128)
        packed = np.empty((Vh, 4, 3, 12), dtype=np.complex128)

        def apply_hop(
            psi_s: np.ndarray,
            fwd_i: Sequence[np.ndarray],
            bwd_i: Sequence[np.ndarray],
            Uf: Sequence[np.ndarray],
            Ub: Sequence[np.ndarray],
        ) -> np.ndarray:
            p0, p1, p2, p3 = psi_s[0], psi_s[1], psi_s[2], psi_s[3]
            o0 = np.zeros((Vh, 3, 12), dtype=np.complex128)
            o1 = np.zeros((Vh, 3, 12), dtype=np.complex128)
            o2 = np.zeros((Vh, 3, 12), dtype=np.complex128)
            o3 = np.zeros((Vh, 3, 12), dtype=np.complex128)

            # mu=0 (X) fwd/bwd: G1
            np.multiply(p3, -1j, out=q0); np.add(q0, p0, out=q0)
            np.multiply(p2, -1j, out=q1); np.add(q1, p1, out=q1)
            np.take(q0, fwd_i[0], axis=0, out=g0); np.matmul(Uf[0], g0, out=c0)
            np.take(q1, fwd_i[0], axis=0, out=g1); np.matmul(Uf[0], g1, out=c1)
            o0 += c0; o1 += c1
            np.multiply(c1, 1j, out=tmp); o2 += tmp
            np.multiply(c0, 1j, out=tmp); o3 += tmp

            np.multiply(p3, 1j, out=q0); np.add(q0, p0, out=q0)
            np.multiply(p2, 1j, out=q1); np.add(q1, p1, out=q1)
            np.take(q0, bwd_i[0], axis=0, out=g0); np.matmul(Ub[0], g0, out=c0)
            np.take(q1, bwd_i[0], axis=0, out=g1); np.matmul(Ub[0], g1, out=c1)
            o0 += c0; o1 += c1
            np.multiply(c1, -1j, out=tmp); o2 += tmp
            np.multiply(c0, -1j, out=tmp); o3 += tmp

            # mu=1 (Y) fwd/bwd: G2
            np.add(p0, p3, out=q0); np.subtract(p1, p2, out=q1)
            np.take(q0, fwd_i[1], axis=0, out=g0); np.matmul(Uf[1], g0, out=c0)
            np.take(q1, fwd_i[1], axis=0, out=g1); np.matmul(Uf[1], g1, out=c1)
            o0 += c0; o1 += c1; o2 -= c1; o3 += c0

            np.subtract(p0, p3, out=q0); np.add(p1, p2, out=q1)
            np.take(q0, bwd_i[1], axis=0, out=g0); np.matmul(Ub[1], g0, out=c0)
            np.take(q1, bwd_i[1], axis=0, out=g1); np.matmul(Ub[1], g1, out=c1)
            o0 += c0; o1 += c1; o2 += c1; o3 -= c0

            # mu=2 (Z) fwd/bwd: G3
            np.multiply(p2, -1j, out=q0); np.add(q0, p0, out=q0)
            np.multiply(p3, 1j, out=q1); np.add(q1, p1, out=q1)
            np.take(q0, fwd_i[2], axis=0, out=g0); np.matmul(Uf[2], g0, out=c0)
            np.take(q1, fwd_i[2], axis=0, out=g1); np.matmul(Uf[2], g1, out=c1)
            o0 += c0; o1 += c1
            np.multiply(c0, 1j, out=tmp); o2 += tmp
            np.multiply(c1, -1j, out=tmp); o3 += tmp

            np.multiply(p2, 1j, out=q0); np.add(q0, p0, out=q0)
            np.multiply(p3, -1j, out=q1); np.add(q1, p1, out=q1)
            np.take(q0, bwd_i[2], axis=0, out=g0); np.matmul(Ub[2], g0, out=c0)
            np.take(q1, bwd_i[2], axis=0, out=g1); np.matmul(Ub[2], g1, out=c1)
            o0 += c0; o1 += c1
            np.multiply(c0, -1j, out=tmp); o2 += tmp
            np.multiply(c1, 1j, out=tmp); o3 += tmp

            # mu=3 (T) fwd/bwd: G4
            np.subtract(p0, p2, out=q0); np.subtract(p1, p3, out=q1)
            np.take(q0, fwd_i[3], axis=0, out=g0); np.matmul(Uf[3], g0, out=c0)
            np.take(q1, fwd_i[3], axis=0, out=g1); np.matmul(Uf[3], g1, out=c1)
            o0 += c0; o1 += c1; o2 -= c0; o3 -= c1

            np.add(p0, p2, out=q0); np.add(p1, p3, out=q1)
            np.take(q0, bwd_i[3], axis=0, out=g0); np.matmul(Ub[3], g0, out=c0)
            np.take(q1, bwd_i[3], axis=0, out=g1); np.matmul(Ub[3], g1, out=c1)
            o0 += c0; o1 += c1; o2 += c0; o3 += c1

            packed[:, 0] = o0; packed[:, 1] = o1; packed[:, 2] = o2; packed[:, 3] = o3
            return packed.reshape(Vh, 12, 12)

        def apply_hop_invA(
            psi_s: np.ndarray,
            fwd_i: Sequence[np.ndarray],
            bwd_i: Sequence[np.ndarray],
            Uf: Sequence[np.ndarray],
            Ub: Sequence[np.ndarray],
            A_inv: np.ndarray,
        ) -> np.ndarray:
            hopped = apply_hop(psi_s, fwd_i, bwd_i, Uf, Ub)
            res = np.matmul(A_inv, hopped).reshape(Vh, 4, 3, 12)
            return np.ascontiguousarray(res.transpose(1, 0, 2, 3))

        def apply_M_hat(xo_s: np.ndarray) -> np.ndarray:
            ye_s = apply_hop_invA(xo_s, fwd_eo, bwd_eo, Uf_e, Ub_e, A_ee_inv)
            return xo_s - apply_hop_invA(ye_s, fwd_oe, bwd_oe, Uf_o, Ub_o, A_oo_inv)

        def dot12_s(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            return np.sum(u.conj() * v, axis=(0, 1, 2))

        b_e = np.ascontiguousarray(b[even_sites])
        b_o = np.ascontiguousarray(b[odd_sites])
        invAe_be_s = np.ascontiguousarray(
            np.matmul(A_ee_inv, b_e).reshape(Vh, 4, 3, 12).transpose(1, 0, 2, 3)
        )
        invAo_bo_s = np.ascontiguousarray(
            np.matmul(A_oo_inv, b_o).reshape(Vh, 4, 3, 12).transpose(1, 0, 2, 3)
        )
        b_hat = invAo_bo_s - apply_hop_invA(invAe_be_s, fwd_oe, bwd_oe, Uf_o, Ub_o, A_oo_inv)

        bhat_norm = np.sqrt(dot12_s(b_hat, b_hat).real)
        active_o = bhat_norm > 0.0
        safe_bhat = np.where(active_o, bhat_norm, 1.0)

        xo = np.zeros_like(b_hat)
        if np.any(active_o):
            r = b_hat.copy()
            r0 = b_hat.copy()
            rho = np.ones(12, dtype=np.complex128)
            alpha = np.ones(12, dtype=np.complex128)
            omega = np.ones(12, dtype=np.complex128)
            v = np.zeros_like(b_hat)
            p = np.zeros_like(b_hat)
            tol_inner = tol_f * 0.25

            for it in range(1, max_it + 1):
                iters = it
                rho_new = dot12_s(r0, r)
                safe_rho = np.where(np.abs(rho) > 1e-300, rho, 1.0)
                safe_omega = np.where(np.abs(omega) > 1e-300, omega, 1.0)
                beta = np.where(active_o, (rho_new / safe_rho) * (alpha / safe_omega), 0.0)
                p = r + beta[None, None, None, :] * (p - omega[None, None, None, :] * v)
                v = apply_M_hat(p)
                denom = dot12_s(r0, v)
                good_d = active_o & (np.abs(denom) > 1e-300)
                alpha = np.where(good_d, rho_new / np.where(good_d, denom, 1.0), 0.0)
                s = r - alpha[None, None, None, :] * v
                sn = np.sqrt(dot12_s(s, s).real) / safe_bhat
                if np.max(np.where(active_o, sn, 0.0)) < tol_inner:
                    xo = xo + alpha[None, None, None, :] * p
                    break
                t_vec = apply_M_hat(s)
                tt = dot12_s(t_vec, t_vec)
                good_t = active_o & (np.abs(tt) > 1e-300)
                omega = np.where(good_t, dot12_s(t_vec, s) / np.where(good_t, tt, 1.0), 0.0)
                xo = xo + alpha[None, None, None, :] * p + omega[None, None, None, :] * s
                r = s - omega[None, None, None, :] * t_vec
                rho = rho_new
                rn = np.sqrt(dot12_s(r, r).real) / safe_bhat
                if np.max(np.where(active_o, rn, 0.0)) < tol_inner:
                    break

        xe_s = invAe_be_s - apply_hop_invA(xo, fwd_eo, bwd_eo, Uf_e, Ub_e, A_ee_inv)
        xe_v = np.ascontiguousarray(xe_s.transpose(1, 0, 2, 3).reshape(Vh, 12, 12))
        xo_v = np.ascontiguousarray(xo.transpose(1, 0, 2, 3).reshape(Vh, 12, 12))

        # Exact full-lattice true residual ||b - D x|| / ||b||
        re = b_e - (np.matmul(A_ee, xe_v) + apply_hop(xo, fwd_eo, bwd_eo, Uf_e, Ub_e))
        ro = b_o - (np.matmul(A_oo, xo_v) + apply_hop(xe_s, fwd_oe, bwd_oe, Uf_o, Ub_o))
        true_res = np.where(
            active, np.sqrt((_dot12_v(re, re) + _dot12_v(ro, ro)).real) / safe_bnorm, 0.0
        ).astype(np.float64)

        x = np.empty((V, 12, 12), dtype=np.complex128)
        x[even_sites] = xe_v
        x[odd_sites] = xo_v
    else:
        idx = np.arange(V, dtype=np.int32).reshape(lt, lz, ly, lx)
        fwd_idx = [np.roll(idx, -1, axis=3 - mu).ravel() for mu in range(4)]
        bwd_idx = [np.roll(idx, 1, axis=3 - mu).ravel() for mu in range(4)]
        hop_scale = [1.0 / xi_eff, 1.0 / xi_eff, 1.0 / xi_eff, 1.0]
        U_fwd = [np.ascontiguousarray(hop_scale[mu] * U_bc[mu].reshape(V, 3, 3)) for mu in range(4)]
        U_bwd = [
            np.ascontiguousarray(
                hop_scale[mu]
                * np.roll(np.swapaxes(U_bc[mu].conj(), -1, -2), 1, axis=3 - mu).reshape(V, 3, 3)
            )
            for mu in range(4)
        ]

        def apply_D(psi: np.ndarray) -> np.ndarray:
            out = np.matmul(A_diag, psi).reshape(V, 4, 3, 12)
            psi4 = psi.reshape(V, 4, 3, 12)
            for mu in range(4):
                pf = psi4[fwd_idx[mu]]
                sp = np.matmul(_PROJ_M_L[mu], pf.reshape(V, 4, 36)).reshape(V, 2, 3, 12)
                sp_c = (
                    np.matmul(U_fwd[mu], sp.transpose(0, 2, 1, 3).reshape(V, 3, 24))
                    .reshape(V, 3, 2, 12)
                    .transpose(0, 2, 1, 3)
                )
                out += np.matmul(_PROJ_M_R[mu], sp_c.reshape(V, 2, 36)).reshape(V, 4, 3, 12)

                pb = psi4[bwd_idx[mu]]
                sp = np.matmul(_PROJ_P_L[mu], pb.reshape(V, 4, 36)).reshape(V, 2, 3, 12)
                sp_c = (
                    np.matmul(U_bwd[mu], sp.transpose(0, 2, 1, 3).reshape(V, 3, 24))
                    .reshape(V, 3, 2, 12)
                    .transpose(0, 2, 1, 3)
                )
                out += np.matmul(_PROJ_P_R[mu], sp_c.reshape(V, 2, 36)).reshape(V, 4, 3, 12)
            return out.reshape(V, 12, 12)

        x = np.zeros_like(b)
        r = b.copy()
        r0 = b.copy()
        rho = np.ones(12, dtype=np.complex128)
        alpha = np.ones(12, dtype=np.complex128)
        omega = np.ones(12, dtype=np.complex128)
        v = np.zeros_like(b)
        p = np.zeros_like(b)

        for it in range(1, max_it + 1):
            iters = it
            rho_new = _dot12_v(r0, r)
            safe_rho = np.where(np.abs(rho) > 1e-300, rho, 1.0)
            safe_omega = np.where(np.abs(omega) > 1e-300, omega, 1.0)
            beta = np.where(active, (rho_new / safe_rho) * (alpha / safe_omega), 0.0)
            p = r + beta[None, None, :] * (p - omega[None, None, :] * v)
            v = apply_D(p)
            denom = _dot12_v(r0, v)
            good_denom = active & (np.abs(denom) > 1e-300)
            alpha = np.where(good_denom, rho_new / np.where(good_denom, denom, 1.0), 0.0)
            s = r - alpha[None, None, :] * v

            s_norm = np.sqrt(_dot12_v(s, s).real) / safe_bnorm
            if np.max(np.where(active, s_norm, 0.0)) < tol_f:
                x = x + alpha[None, None, :] * p
                break

            t_vec = apply_D(s)
            tt = _dot12_v(t_vec, t_vec)
            good_tt = active & (np.abs(tt) > 1e-300)
            omega = np.where(good_tt, _dot12_v(t_vec, s) / np.where(good_tt, tt, 1.0), 0.0)
            x = x + alpha[None, None, :] * p + omega[None, None, :] * s
            r = s - omega[None, None, :] * t_vec
            rho = rho_new
            res = np.where(active, np.sqrt(_dot12_v(r, r).real) / safe_bnorm, 0.0)
            if np.max(res) < tol_f:
                break

        true_r = b - apply_D(x)
        true_res = np.where(active, np.sqrt(_dot12_v(true_r, true_r).real) / safe_bnorm, 0.0).astype(
            np.float64
        )

    # Restore original RHS scale after unit-scaled solve
    x = x * safe_bscale[None, None, :]
    prop_lex = np.ascontiguousarray(
        x.reshape(lt, lz, ly, lx, 4, 3, 4, 3).transpose(0, 1, 2, 3, 4, 6, 5, 7)
    )

    max_active_res = float(np.max(true_res[active])) if np.any(active) else 0.0
    converged = (
        max_active_res <= tol_f
        and bool(np.all(np.isfinite(prop_lex)))
        and bool(np.all(np.isfinite(true_res)))
    )

    if converged and cache_dir is not None and key is not None:
        cache_path = cache_dir / f"solve_{key}.npz"
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp.npz")
            raw_open = getattr(open, "__wrapped__", open)
            with raw_open(tmp, "wb") as fh:
                np.savez(
                    fh,
                    prop=prop_lex,
                    true_res=true_res,
                    iters=np.array([iters], dtype=np.int64),
                    converged=np.array([True], dtype=np.bool_),
                )
            os.replace(tmp, cache_path)
        except Exception:
            pass

    return prop_lex, true_res, iters
