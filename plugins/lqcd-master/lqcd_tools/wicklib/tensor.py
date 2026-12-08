from typing import List, NamedTuple, Union

from .gamma import Gamma
from .quark import QuarkPrefixType


class QuarkFieldTensor(NamedTuple):
    flavor: str
    prefix: QuarkPrefixType
    location: str
    antiquark: bool
    transpose: bool
    spin: str
    color: str

    def __str__(self):
        if self.antiquark:
            if self.transpose:
                return f"{self.flavor}\u0304^T_{{{self.spin},{self.color}}}({self.location}){self.prefix}"
            else:
                return f"{self.flavor}\u0304_{{{self.spin},{self.color}}}({self.location}){self.prefix}"
        else:
            if self.transpose:
                return f"{self.prefix}{self.flavor}^T_{{{self.spin},{self.color}}}({self.location})"
            else:
                return f"{self.prefix}{self.flavor}_{{{self.spin},{self.color}}}({self.location})"


class SpinGammaTensor(NamedTuple):
    gamma: Gamma
    left: str
    right: str

    def __str__(self):
        return f"({self.gamma})_{{{self.left},{self.right}}}"


def _exact_coeff_pair(val: Union[int, float, complex]) -> tuple:
    """Lossless canonical numeric key preserving arbitrary-precision ints (e.g. 2**53 + 1)."""
    if isinstance(val, int) and not isinstance(val, bool):
        return (val, 0)
    if isinstance(val, complex):
        r = 0 if val.real == 0 else val.real
        im = 0 if val.imag == 0 else val.imag
        if isinstance(r, float) and r.is_integer() and abs(r) < (1 << 53):
            r = int(r)
        if isinstance(im, float) and im.is_integer() and abs(im) < (1 << 53):
            im = int(im)
        return (r, im)
    r = 0 if val == 0 else val
    if isinstance(r, float) and r.is_integer() and abs(r) < (1 << 53):
        r = int(r)
    return (r, 0)


class SpinProjectorTensor(NamedTuple):
    factors: List[Union[int, float, complex]]
    left: str
    right: str

    def __str__(self):
        # Include all 16 exact projector coefficients (no lossy float cast on big ints!)
        # so distinct projectors (e.g. P_plus vs P_minus or 2**53+1 vs 2**53) never collide.
        coeff_key = tuple(_exact_coeff_pair(f) for f in self.factors)
        return f"P({coeff_key})_{{{self.left},{self.right}}}"


class ColorDeltaTensor(NamedTuple):
    left: str
    right: str

    def __str__(self):
        return f"δ_{{{self.left},{self.right}}}"


class ColorEpsilonTensor(NamedTuple):
    left: str
    middle: str
    right: str

    def __str__(self):
        return f"ϵ_{{{self.left},{self.middle},{self.right}}}"


SpinColorTensorType = Union[SpinGammaTensor, SpinProjectorTensor, ColorDeltaTensor, ColorEpsilonTensor]
