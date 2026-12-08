"""DeGrand-Rossi Euclidean Dirac gamma algebra and strict parser for PyQUDA.

PyQUDA 4-bit DeGrand-Rossi bitmask convention:
    gamma(n) = gamma_1^{b0} @ gamma_2^{b1} @ gamma_3^{b2} @ gamma_4^{b3}
    where n = b0 + 2*b1 + 4*b2 + 8*b3:
      0  (0b0000): I4
      1  (0b0001): gamma_1 = gamma_x
      2  (0b0010): gamma_2 = gamma_y
      3  (0b0011): gamma_1 @ gamma_2   (NOT gamma_z!)
      4  (0b0100): gamma_3 = gamma_z
      5  (0b0101): gamma_1 @ gamma_3 = +C @ gamma_5
      6  (0b0110): gamma_2 @ gamma_3
      7  (0b0111): gamma_1 @ gamma_2 @ gamma_3 = +gamma_5 @ gamma_4 = -gamma_4 @ gamma_5
      8  (0b1000): gamma_4 = gamma_t
      9  (0b1001): gamma_1 @ gamma_4
      10 (0b1010): gamma_2 @ gamma_4 = C
      11 (0b1011): gamma_1 @ gamma_2 @ gamma_4 = +C @ gamma_1 = +gamma_1 @ C = +gamma_3 @ gamma_5
      12 (0b1100): gamma_3 @ gamma_4
      13 (0b1101): gamma_1 @ gamma_3 @ gamma_4 = -gamma_2 @ gamma_5 = +gamma_5 @ gamma_2
      14 (0b1110): gamma_2 @ gamma_3 @ gamma_4 = +gamma_1 @ gamma_5 = -C @ gamma_3
      15 (0b1111): gamma_1 @ gamma_2 @ gamma_3 @ gamma_4 = gamma_5

IMPORTANT: Never silently fall back on unknown gamma strings; raise ValueError.
"""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass

from .wicklib.gamma import (
    C,
    GAMMA_0,
    GAMMA_1,
    GAMMA_2,
    GAMMA_3,
    GAMMA_4,
    GAMMA_5,
    Gamma,
)

# Canonical PyQUDA basis variable name & GPU definition for every bitmask 0..15.
# Every basis entry represents +1 * pyquda_utils.gamma.gamma(idx).
BASIS_VAR_INFO: dict[int, tuple[str, str]] = {
    0: ("I4", "I4 = cp.eye(4, dtype=cp.complex128)"),
    1: ("Gx", "Gx = cp.asarray(gamma.gamma(1), dtype=cp.complex128)"),
    2: ("Gy", "Gy = cp.asarray(gamma.gamma(2), dtype=cp.complex128)"),
    3: ("G12", "G12 = cp.asarray(gamma.gamma(3), dtype=cp.complex128)"),
    4: ("Gz", "Gz = cp.asarray(gamma.gamma(4), dtype=cp.complex128)"),
    5: ("Cg5", "Cg5 = cp.asarray(gamma.gamma(5), dtype=cp.complex128)  # = C @ G5"),
    6: ("G23", "G23 = cp.asarray(gamma.gamma(6), dtype=cp.complex128)"),
    7: ("G5Gt", "G5Gt = cp.asarray(gamma.gamma(7), dtype=cp.complex128)  # = G5 @ Gt = -Gt @ G5"),
    8: ("Gt", "Gt = cp.asarray(gamma.gamma(8), dtype=cp.complex128)"),
    9: ("G14", "G14 = cp.asarray(gamma.gamma(9), dtype=cp.complex128)"),
    10: ("Cmat", "Cmat = cp.asarray(gamma.gamma(10), dtype=cp.complex128)  # = gamma(2) @ gamma(8)"),
    11: ("Cg1", "Cg1 = cp.asarray(gamma.gamma(11), dtype=cp.complex128)  # = C @ Gx = Gx @ C"),
    12: ("G34", "G34 = cp.asarray(gamma.gamma(12), dtype=cp.complex128)"),
    13: ("G5Gy", "G5Gy = cp.asarray(gamma.gamma(13), dtype=cp.complex128)  # = G5 @ Gy = -Gy @ G5"),
    14: ("GxG5", "GxG5 = cp.asarray(gamma.gamma(14), dtype=cp.complex128)  # = Gx @ G5"),
    15: ("G5", "G5 = cp.asarray(gamma.gamma(15), dtype=cp.complex128)"),
}

# Exact single-token alias map (case-insensitive normalized keys -> Gamma).
# Composite matrices are constructed via exact Gamma.__matmul__ so signs are never guessed.
_SINGLE_TOKEN_GAMMAS: dict[str, Gamma] = {
    # Identity
    "i": GAMMA_0,
    "i4": GAMMA_0,
    "1": GAMMA_0,
    "id": GAMMA_0,
    "identity": GAMMA_0,
    "scalar": GAMMA_0,
    "g0": GAMMA_0,
    "gamma0": GAMMA_0,
    "gamma_0": GAMMA_0,
    # Single spatial / temporal Euclidean gammas
    "g1": GAMMA_1,
    "gamma1": GAMMA_1,
    "gamma_1": GAMMA_1,
    "gx": GAMMA_1,
    "gammax": GAMMA_1,
    "gamma_x": GAMMA_1,
    "g2": GAMMA_2,
    "gamma2": GAMMA_2,
    "gamma_2": GAMMA_2,
    "gy": GAMMA_2,
    "gammay": GAMMA_2,
    "gamma_y": GAMMA_2,
    "g3": GAMMA_3,
    "gamma3": GAMMA_3,
    "gamma_3": GAMMA_3,
    "gz": GAMMA_3,
    "gammaz": GAMMA_3,
    "gamma_z": GAMMA_3,
    "g4": GAMMA_4,
    "gamma4": GAMMA_4,
    "gamma_4": GAMMA_4,
    "gt": GAMMA_4,
    "gammat": GAMMA_4,
    "gamma_t": GAMMA_4,
    # Pseudoscalar
    "g5": GAMMA_5,
    "gamma5": GAMMA_5,
    "gamma_5": GAMMA_5,
    "pseudoscalar": GAMMA_5,
    # Charge conjugation C = gamma_2 @ gamma_4
    "c": C,
    "cmat": C,
    # C @ gamma_mu and gamma_mu @ C diquark matrices
    "cg5": C @ GAMMA_5,
    "c_g5": C @ GAMMA_5,
    "cgamma5": C @ GAMMA_5,
    "c_gamma5": C @ GAMMA_5,
    "c_gamma_5": C @ GAMMA_5,
    "g5c": GAMMA_5 @ C,
    "cg1": C @ GAMMA_1,
    "cgx": C @ GAMMA_1,
    "c_g1": C @ GAMMA_1,
    "c_gx": C @ GAMMA_1,
    "cgamma1": C @ GAMMA_1,
    "cgammax": C @ GAMMA_1,
    "c_gamma_x": C @ GAMMA_1,
    "g1c": GAMMA_1 @ C,
    "gxc": GAMMA_1 @ C,
    "cg2": C @ GAMMA_2,
    "cgy": C @ GAMMA_2,
    "c_g2": C @ GAMMA_2,
    "c_gy": C @ GAMMA_2,
    "g2c": GAMMA_2 @ C,
    "gyc": GAMMA_2 @ C,
    "cg3": C @ GAMMA_3,
    "cgz": C @ GAMMA_3,
    "c_g3": C @ GAMMA_3,
    "c_gz": C @ GAMMA_3,
    "g3c": GAMMA_3 @ C,
    "gzc": GAMMA_3 @ C,
    "cg4": C @ GAMMA_4,
    "cgt": C @ GAMMA_4,
    "c_g4": C @ GAMMA_4,
    "c_gt": C @ GAMMA_4,
    "g4c": GAMMA_4 @ C,
    "gtc": GAMMA_4 @ C,
    # Axial-vector gammas: gamma_mu @ gamma_5
    "g1g5": GAMMA_1 @ GAMMA_5,
    "gxg5": GAMMA_1 @ GAMMA_5,
    "gamma1gamma5": GAMMA_1 @ GAMMA_5,
    "gammaxgamma5": GAMMA_1 @ GAMMA_5,
    "gamma_1_gamma_5": GAMMA_1 @ GAMMA_5,
    "gamma_x_gamma_5": GAMMA_1 @ GAMMA_5,
    "axial_x": GAMMA_1 @ GAMMA_5,
    "g2g5": GAMMA_2 @ GAMMA_5,
    "gyg5": GAMMA_2 @ GAMMA_5,
    "gamma2gamma5": GAMMA_2 @ GAMMA_5,
    "gammaygamma5": GAMMA_2 @ GAMMA_5,
    "gamma_2_gamma_5": GAMMA_2 @ GAMMA_5,
    "gamma_y_gamma_5": GAMMA_2 @ GAMMA_5,
    "axial_y": GAMMA_2 @ GAMMA_5,
    "g3g5": GAMMA_3 @ GAMMA_5,
    "gzg5": GAMMA_3 @ GAMMA_5,
    "gamma3gamma5": GAMMA_3 @ GAMMA_5,
    "gammazgamma5": GAMMA_3 @ GAMMA_5,
    "gamma_3_gamma_5": GAMMA_3 @ GAMMA_5,
    "gamma_z_gamma_5": GAMMA_3 @ GAMMA_5,
    "axial_z": GAMMA_3 @ GAMMA_5,
    "g4g5": GAMMA_4 @ GAMMA_5,
    "gtg5": GAMMA_4 @ GAMMA_5,
    "gamma4gamma5": GAMMA_4 @ GAMMA_5,
    "gammatgamma5": GAMMA_4 @ GAMMA_5,
    "gamma_4_gamma_5": GAMMA_4 @ GAMMA_5,
    "gamma_t_gamma_5": GAMMA_4 @ GAMMA_5,
    "axial_t": GAMMA_4 @ GAMMA_5,
    # Reversed gamma_5 @ gamma_mu
    "g5g1": GAMMA_5 @ GAMMA_1,
    "g5gx": GAMMA_5 @ GAMMA_1,
    "g5g2": GAMMA_5 @ GAMMA_2,
    "g5gy": GAMMA_5 @ GAMMA_2,
    "g5g3": GAMMA_5 @ GAMMA_3,
    "g5gz": GAMMA_5 @ GAMMA_3,
    "g5g4": GAMMA_5 @ GAMMA_4,
    "g5gt": GAMMA_5 @ GAMMA_4,
    # Two-index tensor products gamma_mu @ gamma_nu
    "g1g2": GAMMA_1 @ GAMMA_2,
    "gxgy": GAMMA_1 @ GAMMA_2,
    "g12": GAMMA_1 @ GAMMA_2,
    "g2g1": GAMMA_2 @ GAMMA_1,
    "g1g3": GAMMA_1 @ GAMMA_3,
    "gxgz": GAMMA_1 @ GAMMA_3,
    "g13": GAMMA_1 @ GAMMA_3,
    "g3g1": GAMMA_3 @ GAMMA_1,
    "g1g4": GAMMA_1 @ GAMMA_4,
    "gxgt": GAMMA_1 @ GAMMA_4,
    "g14": GAMMA_1 @ GAMMA_4,
    "g4g1": GAMMA_4 @ GAMMA_1,
    "g2g3": GAMMA_2 @ GAMMA_3,
    "gygz": GAMMA_2 @ GAMMA_3,
    "g23": GAMMA_2 @ GAMMA_3,
    "g3g2": GAMMA_3 @ GAMMA_2,
    "g2g4": GAMMA_2 @ GAMMA_4,
    "gygt": GAMMA_2 @ GAMMA_4,
    "g24": GAMMA_2 @ GAMMA_4,
    "g4g2": GAMMA_4 @ GAMMA_2,
    "g3g4": GAMMA_3 @ GAMMA_4,
    "gzgt": GAMMA_3 @ GAMMA_4,
    "g34": GAMMA_3 @ GAMMA_4,
    "g4g3": GAMMA_4 @ GAMMA_3,
}

_GAMMA_CALL_RE = re.compile(r"^(?:gamma\.)?gamma\(\s*(\d+)\s*\)$", re.IGNORECASE)

VECTOR_AVG_ALIASES = frozenset(
    {"vector", "vector_avg", "spatial_vector", "vector_spatial", "gamma_i", "gi", "spatial_avg"}
)

VALID_FLAVORS = frozenset({"u", "d", "l", "s", "c", "b", "t"})
LIGHT_FLAVORS = frozenset({"u", "d", "l"})


@dataclass(frozen=True)
class GammaSpec:
    """Resolved Dirac gamma matrix specification."""

    raw: str
    gamma: Gamma

    @property
    def index(self) -> int:
        return self.gamma.index

    @property
    def factor(self) -> int:
        val = self.gamma.factor
        if isinstance(val, complex):
            if abs(val.imag) > 1e-12:
                raise ValueError(f"Non-real gamma sign factor: {val}")
            val = val.real
        return int(round(val))

    @property
    def basis_var(self) -> str:
        return BASIS_VAR_INFO[self.index][0]

    @property
    def pyquda_expr(self) -> str:
        """Exact PyQUDA expression evaluating to this Gamma (including sign)."""
        if self.factor == 1:
            return f"gamma.gamma({self.index})"
        if self.factor == -1:
            return f"-gamma.gamma({self.index})"
        return f"({self.factor}) * gamma.gamma({self.index})"

    @property
    def is_antisymmetric(self) -> bool:
        """True iff M^T == -M (vanishes in identical-flavor diquark eps_{abc} q_a^T M q_b)."""
        return self.gamma.T.factor == -self.gamma.factor


def normalize_flavor(flavor: str, *, field_name: str = "flavor") -> str:
    """Validate and normalize a quark flavor string."""
    if not isinstance(flavor, str) or not flavor.strip():
        raise ValueError(f"{field_name} must be a non-empty quark flavor string (e.g. 'u','d','s','c','b')")
    f = flavor.strip().lower()
    if f not in VALID_FLAVORS:
        raise ValueError(
            f"Unknown {field_name} {flavor!r}. Supported quark flavors: {sorted(VALID_FLAVORS)}"
        )
    return f


def flavor_prop_var(flavor: str) -> str:
    """Map quark flavor -> standard PyQUDA propagator variable name."""
    f = normalize_flavor(flavor)
    return "prop_l" if f in LIGHT_FLAVORS else f"prop_{f}"


def flavor_dirac_var(flavor: str) -> str:
    """Map quark flavor -> standard PyQUDA Dirac solver variable name."""
    f = normalize_flavor(flavor)
    return "dirac_l" if f in LIGHT_FLAVORS else f"dirac_{f}"


def validate_tseq(tseq: int | str) -> str:
    """Strictly validate tseq (absolute global sink timeslice): nonnegative int or single identifier.

    Rejects booleans, negative ints, arbitrary Python expressions (e.g. 'int(8)'),
    keywords, and code-injection strings.
    """
    if isinstance(tseq, bool):
        raise ValueError("tseq must be a nonnegative integer or variable identifier, not bool.")
    if isinstance(tseq, int):
        if tseq < 0:
            raise ValueError(f"tseq must be a nonnegative global sink timeslice, got {tseq}.")
        return str(tseq)
    if isinstance(tseq, str):
        s = tseq.strip()
        if not s:
            raise ValueError("tseq must not be empty.")
        if s.isascii() and s.isdigit():
            return str(int(s))
        if s.isascii() and s.isidentifier() and not keyword.iskeyword(s):
            return s
        raise ValueError(
            f"Invalid tseq {tseq!r}: expected a nonnegative integer (e.g. 8) or a single "
            "non-keyword Python identifier (e.g. 't_sink'), not an arbitrary expression."
        )
    raise ValueError(f"tseq must be an int or str identifier, got {type(tseq).__name__}.")


def sanitize_comment_label(label: str, *, field_name: str = "label") -> str:
    """Validate that a label interpolated into generated comments contains no CR/LF or control chars."""
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    if any(ch in label for ch in ("\r", "\n", "\x00")):
        raise ValueError(f"{field_name} must be a single-line string without CR/LF characters: {label!r}")
    return label.strip()


def parse_gamma(spec: str) -> GammaSpec:
    """Strictly parse a Dirac gamma specification into an exact DeGrand-Rossi Gamma.

    Accepts single names (`gamma5`, `g5`, `gamma_x`, `gx`, `g1`, `I4`, `Cg5`, `Cg1`,
    `g1C`, `g1g5`, `gtg5`, `g4g5`, `gamma(14)`), optional leading `+/-`, and `@` or `*`
    matrix products (`gamma_x@gamma_5`, `C@gamma_x`, `gamma_x@C`, `G5 @ Gt`).

    Raises ValueError on any unrecognized token or incomplete product (e.g. 'g5@') —
    NEVER silently falls back.
    """
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(
            "Gamma specification must be a non-empty string (e.g. 'gamma5', 'g1', 'gamma_x@gamma_5', 'Cg5', 'Cg1')."
        )
    if any(ch in spec for ch in ("\r", "\n", "\x00")):
        raise ValueError(
            f"Gamma specification must be a single-line string without CR/LF characters: {spec!r}"
        )
    text = spec.strip()
    sign = 1
    while text and text[0] in "+-":
        if text[0] == "-":
            sign = -sign
        text = text[1:].strip()
    if not text:
        raise ValueError(f"Invalid gamma specification: {spec!r}")

    # Strip optional LaTeX backslashes (\gamma_5 -> gamma_5)
    cleaned = text.replace("\\", "")
    # Split on matrix product operators '@' or '*' WITHOUT dropping empty segments
    raw_parts = re.split(r"[@*]", cleaned)
    parts = [p.strip() for p in raw_parts]
    if not parts or any(not p for p in parts):
        raise ValueError(
            f"Incomplete or malformed gamma product {spec!r}: empty operand around '@' or '*'."
        )

    acc = Gamma(0, sign)
    for part in parts:
        part_sign = 1
        while part and part[0] in "+-":
            if part[0] == "-":
                part_sign = -part_sign
            part = part[1:].strip()
        if not part:
            raise ValueError(f"Empty factor in gamma expression {spec!r}")

        m_call = _GAMMA_CALL_RE.match(part)
        if m_call:
            idx = int(m_call.group(1))
            if not (0 <= idx <= 15):
                raise ValueError(
                    f"PyQUDA gamma index out of range in {spec!r}: {idx} (must be 0..15)"
                )
            acc = acc @ Gamma(idx, part_sign)
            continue

        key = part.lower().replace(" ", "")
        if key in _SINGLE_TOKEN_GAMMAS:
            g = _SINGLE_TOKEN_GAMMAS[key]
            acc = acc @ Gamma(g.index, g.factor * part_sign)
            continue

        raise ValueError(
            f"Unknown gamma matrix {part!r} in {spec!r}. "
            "Valid examples: 'I4', 'gamma0', 'gamma1'..'gamma5', 'g1'..'g5', "
            "'gamma_x'/'gamma_y'/'gamma_z'/'gamma_t', 'gx'/'gy'/'gz'/'gt', "
            "'g1g5'..'g4g5', 'gtg5', 'gamma_x@gamma_5', 'Cmat', 'Cg5', 'Cg1', 'g1C', 'gamma(0)'..'gamma(15)'."
        )

    return GammaSpec(raw=spec, gamma=acc)


def basis_def_lines(indices: set[int] | list[int]) -> list[str]:
    """Return sorted GPU variable definition lines for a set of PyQUDA gamma bitmasks."""
    lines: list[str] = []
    for idx in sorted(set(indices)):
        if idx not in BASIS_VAR_INFO:
            raise ValueError(f"Invalid gamma bitmask index: {idx}")
        lines.append(BASIS_VAR_INFO[idx][1])
    return lines


# ---------------------------------------------------------------------------
# Pure-Python 4x4 DeGrand-Rossi matrices (for zero-dep algebraic self-tests)
# ---------------------------------------------------------------------------

_I4_MAT: list[list[complex]] = [
    [1 + 0j if r == c else 0j for c in range(4)] for r in range(4)
]
_G1_MAT: list[list[complex]] = [
    [0j, 0j, 0j, 1j],
    [0j, 0j, 1j, 0j],
    [0j, -1j, 0j, 0j],
    [-1j, 0j, 0j, 0j],
]
_G2_MAT: list[list[complex]] = [
    [0j, 0j, 0j, -1 + 0j],
    [0j, 0j, 1 + 0j, 0j],
    [0j, 1 + 0j, 0j, 0j],
    [-1 + 0j, 0j, 0j, 0j],
]
_G3_MAT: list[list[complex]] = [
    [0j, 0j, 1j, 0j],
    [0j, 0j, 0j, -1j],
    [-1j, 0j, 0j, 0j],
    [0j, 1j, 0j, 0j],
]
_G4_MAT: list[list[complex]] = [
    [0j, 0j, 1 + 0j, 0j],
    [0j, 0j, 0j, 1 + 0j],
    [1 + 0j, 0j, 0j, 0j],
    [0j, 1 + 0j, 0j, 0j],
]


def matmul4(a: list[list[complex]], b: list[list[complex]]) -> list[list[complex]]:
    return [
        [sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)]
        for r in range(4)
    ]


def degrand_rossi_matrix(idx: int) -> list[list[complex]]:
    """Return the exact 4x4 DeGrand-Rossi matrix for PyQUDA gamma.gamma(idx)."""
    if not (0 <= idx <= 15):
        raise ValueError(f"gamma index must be 0..15, got {idx}")
    m = [row[:] for row in _I4_MAT]
    if idx & 1:
        m = matmul4(m, _G1_MAT)
    if idx & 2:
        m = matmul4(m, _G2_MAT)
    if idx & 4:
        m = matmul4(m, _G3_MAT)
    if idx & 8:
        m = matmul4(m, _G4_MAT)
    return m
