from typing import Dict, List, Optional, Tuple, Union

try:
    import sympy
except ImportError:
    sympy = None

from .index import SpinIndex, ColorIndex, SpinEinsumIndex, ColorEinsumIndex, IndexMap
from .gamma import Gamma, GAMMA_5
from .quark import QuarkPrefixType, QuarkLocal, QuarkLink, QuarkSmearing, QuarkDerivative
from .tensor import (
    SpinColorTensorType,
    QuarkFieldTensor,
    SpinGammaTensor,
    SpinProjectorTensor,
    ColorDeltaTensor,
    ColorEpsilonTensor,
)


class _UnionFind:
    """Disjoint-set structure for order-independent delta-index equivalence resolution."""

    def __init__(self) -> None:
        self._parent: Dict[str, str] = {}

    def find(self, key: str) -> str:
        root = key
        while self._parent.get(root, root) != root:
            root = self._parent[root]
        cur = key
        while self._parent.get(cur, cur) != root:
            nxt = self._parent[cur]
            self._parent[cur] = root
            cur = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Deterministic canonical representative
            if ra < rb:
                self._parent[rb] = ra
            else:
                self._parent[ra] = rb


class AdjacencyEdge:
    def __init__(self) -> None:
        self.flavor: Optional[str] = None
        self.sink: Optional[str] = None
        self.source: Optional[str] = None
        self.prefix: QuarkPrefixType = QuarkLocal()
        self.suffix: QuarkPrefixType = QuarkLocal()
        self.conjugate = ""

    def set(self, quark: QuarkFieldTensor, antiquark: QuarkFieldTensor) -> None:
        if quark.flavor != antiquark.flavor:
            raise ValueError("contracted quark and antiquark should have the same flavor")
        self.flavor = quark.flavor
        self.sink, self.source = quark.location, antiquark.location
        self.prefix, self.suffix = quark.prefix, antiquark.prefix

    def adjoint(self) -> None:
        self.source, self.sink = self.sink, self.source
        self.prefix, self.suffix = self.suffix.adjoint(), self.prefix.adjoint()
        self.conjugate = "" if self.conjugate else "^*"

    def should_adjoint(self, order: List[str]) -> bool:
        return (
            self.flavor is not None
            and self.sink in order
            and self.source in order
            and order.index(self.sink) > order.index(self.source)
        )

    def degenerate(self):
        if self.flavor in ("u", "d"):
            self.flavor = "l"

    def __str__(self) -> str:
        if self.flavor is None:
            return "0"
        else:
            return f"{self.prefix}{self.flavor}{self.conjugate}({self.sink},{self.source}){self.suffix}"


class AdjacencyTerm:
    def __init__(self, num_quark: int, factor: Union[int, float, complex], tensors: List[SpinColorTensorType]) -> None:
        self.num_quark = num_quark
        self.factor = factor
        self.tensors = list(tensors)
        self.matrix: List[List[AdjacencyEdge]] = [[AdjacencyEdge() for _ in range(num_quark)] for _ in range(num_quark)]
        self.spin_indices: List[SpinIndex] = []
        self.color_indices: List[ColorIndex] = []

    def _swap_index(self, idx: str, snk: str, src: str) -> str:
        if idx == src:
            return snk
        elif idx == snk:
            return src
        else:
            return idx

    def _gamma_apply_gamma_5(self, left: str, right: str, gamma: Gamma, snk: str, src: str) -> Tuple[int, Gamma]:
        if left in (snk, src):
            gamma = GAMMA_5 @ gamma
        if right in (snk, src):
            gamma = gamma @ GAMMA_5
        factor = 1
        if gamma.factor == -1:
            factor = -1
        elif gamma.factor != 1:
            raise ValueError("unexpected factor found when swapping spin indices")
        return factor, Gamma(gamma.index)

    def _projector_apply_gamma_5(
        self, left: str, right: str, factors: List[Union[int, float, complex]], snk: str, src: str
    ) -> List[Union[int, float, complex]]:
        new_factors: List[Union[int, float, complex]] = [0 for _ in range(16)]
        if left in (snk, src):
            for i in range(16):
                if factors[i] != 0:
                    gamma = GAMMA_5 @ Gamma(i, factors[i])
                    new_factors[gamma.index] += gamma.factor
            factors = new_factors
        new_factors = [0 for _ in range(16)]
        if right in (snk, src):
            for i in range(16):
                if factors[i] != 0:
                    gamma = Gamma(i, factors[i]) @ GAMMA_5
                    new_factors[gamma.index] += gamma.factor
            factors = new_factors
        return factors

    def spin_swap(self, row: int, col: int) -> int:
        spin_snk = f"α{row}"
        spin_src = f"β{col}"
        factor = 1
        for i, tensor in enumerate(self.tensors):
            if isinstance(tensor, SpinGammaTensor):
                gamma, left, right = tensor
                left = self._swap_index(left, spin_snk, spin_src)
                right = self._swap_index(right, spin_snk, spin_src)
                gamma_factor, gamma = self._gamma_apply_gamma_5(left, right, gamma, spin_snk, spin_src)
                factor *= gamma_factor
                tensor = SpinGammaTensor(gamma, left, right)
                self.tensors[i] = tensor
            elif isinstance(tensor, SpinProjectorTensor):
                factors, left, right = tensor
                left = self._swap_index(left, spin_snk, spin_src)
                right = self._swap_index(right, spin_snk, spin_src)
                factors = self._projector_apply_gamma_5(left, right, factors, spin_snk, spin_src)
                tensor = SpinProjectorTensor(factors, left, right)
                self.tensors[i] = tensor
        return factor

    def color_swap(self, row: int, col: int) -> None:
        color_snk = f"a{row}"
        color_src = f"b{col}"
        for i, tensor in enumerate(self.tensors):
            if isinstance(tensor, ColorDeltaTensor):
                left, right = tensor
                left = self._swap_index(left, color_snk, color_src)
                right = self._swap_index(right, color_snk, color_src)
                self.tensors[i] = ColorDeltaTensor(left, right)
            elif isinstance(tensor, ColorEpsilonTensor):
                left, middle, right = tensor
                left = self._swap_index(left, color_snk, color_src)
                middle = self._swap_index(middle, color_snk, color_src)
                right = self._swap_index(right, color_snk, color_src)
                self.tensors[i] = ColorEpsilonTensor(left, middle, right)

    def simplify(self, degenerate: bool = False, order: Optional[List[str]] = None) -> None:
        for row, row_vector in enumerate(self.matrix):
            for col, edge in enumerate(row_vector):
                if order is not None and edge.should_adjoint(order):
                    edge.adjoint()
                    self.factor *= self.spin_swap(row, col)
                    self.color_swap(row, col)
                if degenerate:
                    edge.degenerate()

    def _resolve_delta_equivalences(
        self,
    ) -> Tuple[_UnionFind, _UnionFind, List[str], List[str], Union[int, float, complex]]:
        """Resolve all spin/color Kronecker delta equivalence classes before label allocation.

        Returns `(spin_uf, color_uf, delta_spin_names, delta_color_names, delta_scalar_factor)`
        so closed delta loops that vanish from every surviving operand contribute their exact
        trace dimension (4 per closed spin loop, 3 per closed color loop).
        """
        spin_uf = _UnionFind()
        color_uf = _UnionFind()
        delta_spin_names: List[str] = []
        delta_color_names: List[str] = []
        delta_factor: Union[int, float, complex] = 1
        for tensor in self.tensors:
            if isinstance(tensor, SpinGammaTensor) and tensor.gamma.index == 0:
                spin_uf.union(tensor.left, tensor.right)
                delta_spin_names.append(tensor.left)
                delta_factor *= tensor.gamma.factor
            elif isinstance(tensor, ColorDeltaTensor):
                color_uf.union(tensor.left, tensor.right)
                delta_color_names.append(tensor.left)
        return spin_uf, color_uf, delta_spin_names, delta_color_names, delta_factor

    @staticmethod
    def _closed_loop_trace_factor(
        spin_uf: _UnionFind,
        color_uf: _UnionFind,
        delta_spin_names: List[str],
        delta_color_names: List[str],
        used_spin_roots: set,
        used_color_roots: set,
    ) -> int:
        closed_spin = {spin_uf.find(n) for n in delta_spin_names} - used_spin_roots
        closed_color = {color_uf.find(n) for n in delta_color_names} - used_color_roots
        return (4 ** len(closed_spin)) * (3 ** len(closed_color))

    @staticmethod
    def _format_edge_operand(edge: AdjacencyEdge) -> str:
        # Prefix & suffix endpoints use the stored (origin, location) order verbatim.
        # For antiquarks, QuarkField.to_tensor already applied QuarkLink.adjoint(), so
        # edge.suffix has origin=location_of_displaced_field and location=origin_point;
        # do NOT reverse (origin, location) a second time here!
        link_prefix = (
            f"W_{edge.prefix.origin}_{edge.prefix.location}_" if isinstance(edge.prefix, QuarkLink) else ""
        )
        link_suffix = (
            f"_W_{edge.suffix.origin}_{edge.suffix.location}" if isinstance(edge.suffix, QuarkLink) else ""
        )
        nabla_prefix = f"D_{edge.prefix.direction}_" if isinstance(edge.prefix, QuarkDerivative) else ""
        nabla_suffix = f"_D_{edge.suffix.direction}" if isinstance(edge.suffix, QuarkDerivative) else ""
        smearing_prefix = f"S_{edge.prefix.rho}_" if isinstance(edge.prefix, QuarkSmearing) else ""
        smearing_suffix = f"_S_{edge.suffix.rho}" if isinstance(edge.suffix, QuarkSmearing) else ""
        conj = ".conj()" if edge.conjugate else ""
        return (
            f"{link_prefix}{nabla_prefix}{smearing_prefix}"
            f"propag_{edge.flavor}_{edge.sink}_{edge.source}"
            f"{smearing_suffix}{nabla_suffix}{link_suffix}"
            f"{conj}"
        )

    def to_einsum(self) -> Tuple[Union[int, float, complex], str, List[str]]:
        spin_uf, color_uf, d_spin, d_color, d_fac = self._resolve_delta_equivalences()
        index_map = IndexMap()
        subscripts: List[str] = []
        operands: List[str] = []
        used_spin_roots: set = set()
        used_color_roots: set = set()

        SpinEinsumIndex.reset()
        ColorEinsumIndex.reset()

        for tensor in self.tensors:
            if isinstance(tensor, SpinGammaTensor) and tensor.gamma.index == 0:
                continue
            elif isinstance(tensor, SpinGammaTensor):
                rs_l, rs_r = spin_uf.find(tensor.left), spin_uf.find(tensor.right)
                used_spin_roots.update((rs_l, rs_r))
                A = index_map.setdefault_spin(rs_l, SpinEinsumIndex)
                B = index_map.setdefault_spin(rs_r, SpinEinsumIndex)
                subscripts.append(A + B)
                operands.append(f"gamma({tensor.gamma.index})")
            elif isinstance(tensor, SpinProjectorTensor):
                rs_l, rs_r = spin_uf.find(tensor.left), spin_uf.find(tensor.right)
                used_spin_roots.update((rs_l, rs_r))
                A = index_map.setdefault_spin(rs_l, SpinEinsumIndex)
                B = index_map.setdefault_spin(rs_r, SpinEinsumIndex)
                subscripts.append(A + B)
                operands.append("projector")
            elif isinstance(tensor, ColorDeltaTensor):
                continue
            elif isinstance(tensor, ColorEpsilonTensor):
                rc_l = color_uf.find(tensor.left)
                rc_m = color_uf.find(tensor.middle)
                rc_r = color_uf.find(tensor.right)
                used_color_roots.update((rc_l, rc_m, rc_r))
                a = index_map.setdefault_color(rc_l, ColorEinsumIndex)
                b = index_map.setdefault_color(rc_m, ColorEinsumIndex)
                c = index_map.setdefault_color(rc_r, ColorEinsumIndex)
                subscripts.append(a + b + c)
                operands.append("epsilon")

        has_ellipsis = False
        for row, row_vec in enumerate(self.matrix):
            for col, edge in enumerate(row_vec):
                if edge.flavor is not None:
                    rs_a, rs_b = spin_uf.find(f"α{row}"), spin_uf.find(f"β{col}")
                    rc_a, rc_b = color_uf.find(f"a{row}"), color_uf.find(f"b{col}")
                    used_spin_roots.update((rs_a, rs_b))
                    used_color_roots.update((rc_a, rc_b))
                    A = index_map.setdefault_spin(rs_a, SpinEinsumIndex)
                    B = index_map.setdefault_spin(rs_b, SpinEinsumIndex)
                    a = index_map.setdefault_color(rc_a, ColorEinsumIndex)
                    b = index_map.setdefault_color(rc_b, ColorEinsumIndex)
                    subscripts.append("..." + A + B + a + b)
                    operands.append(self._format_edge_operand(edge))
                    has_ellipsis = True

        loop_mult = self._closed_loop_trace_factor(
            spin_uf, color_uf, d_spin, d_color, used_spin_roots, used_color_roots
        )
        total_factor = self.factor * d_fac * loop_mult
        if not operands:
            # Pure scalar contraction (e.g. closed delta traces only): emit a usable 0-D
            # scalar unit operand so `np.einsum("->", 1.0)` and `opt_einsum.contract` execute directly!
            return total_factor, "->", ["1"]
        rhs = "..." if has_ellipsis else ""
        return total_factor, ",".join(subscripts) + "->" + rhs, operands

    def to_einsum_interleaved(
        self,
        *,
        lattice_axes: Tuple[int, ...] = (0, 1, 2, 3, 4),
        fixed_locations: Tuple[str, ...] = ("y",),
    ) -> Tuple[Union[int, float, complex], List[Tuple[int, ...]], List[str]]:
        """Emit collision-free integer-labeled operand index tuples (for arbitrarily many indices).

        Lattice axes `(0, 1, 2, 3, 4)` represent `(w, t, z, y, x)`. Propagator edges
        with `sink == source in fixed_locations` (fixed source loops) receive ONLY
        spin/color indices (no running lattice axes).
        """
        spin_uf, color_uf, d_spin, d_color, d_fac = self._resolve_delta_equivalences()
        next_id = max(lattice_axes) + 1 if lattice_axes else 0
        spin_ids: Dict[str, int] = {}
        color_ids: Dict[str, int] = {}
        used_spin_roots: set = set()
        used_color_roots: set = set()

        def _get_spin(key: str) -> int:
            nonlocal next_id
            canon = spin_uf.find(key)
            used_spin_roots.add(canon)
            if canon not in spin_ids:
                spin_ids[canon] = next_id
                next_id += 1
            return spin_ids[canon]

        def _get_color(key: str) -> int:
            nonlocal next_id
            canon = color_uf.find(key)
            used_color_roots.add(canon)
            if canon not in color_ids:
                color_ids[canon] = next_id
                next_id += 1
            return color_ids[canon]

        index_tuples: List[Tuple[int, ...]] = []
        operands: List[str] = []

        for tensor in self.tensors:
            if isinstance(tensor, SpinGammaTensor) and tensor.gamma.index == 0:
                continue
            elif isinstance(tensor, SpinGammaTensor):
                index_tuples.append((_get_spin(tensor.left), _get_spin(tensor.right)))
                operands.append(f"gamma({tensor.gamma.index})")
            elif isinstance(tensor, SpinProjectorTensor):
                index_tuples.append((_get_spin(tensor.left), _get_spin(tensor.right)))
                operands.append("projector")
            elif isinstance(tensor, ColorDeltaTensor):
                continue
            elif isinstance(tensor, ColorEpsilonTensor):
                index_tuples.append(
                    (
                        _get_color(tensor.left),
                        _get_color(tensor.middle),
                        _get_color(tensor.right),
                    )
                )
                operands.append("epsilon")

        for row, row_vec in enumerate(self.matrix):
            for col, edge in enumerate(row_vec):
                if edge.flavor is not None:
                    sc = (
                        _get_spin(f"α{row}"),
                        _get_spin(f"β{col}"),
                        _get_color(f"a{row}"),
                        _get_color(f"b{col}"),
                    )
                    if edge.sink == edge.source and edge.sink in fixed_locations:
                        index_tuples.append(sc)
                    else:
                        index_tuples.append(lattice_axes + sc)
                    operands.append(self._format_edge_operand(edge))

        loop_mult = self._closed_loop_trace_factor(
            spin_uf, color_uf, d_spin, d_color, used_spin_roots, used_color_roots
        )
        total_factor = self.factor * d_fac * loop_mult
        if not operands:
            # Pure scalar contraction (e.g. closed delta traces only): emit a usable 0-D
            # scalar unit operand so `np.einsum(1.0, (), ())` / `opt_einsum.contract(1.0, (), ())` execute directly!
            return total_factor, [()], ["1"]
        return total_factor, index_tuples, operands

    def signature(self) -> str:
        matrix_str = "[" + ", ".join(["[" + ", ".join(str(edge) for edge in row) + "]" for row in self.matrix]) + "]"
        parts = [str(t) for t in self.tensors]
        parts.append(f"A={matrix_str}")
        content = " ".join(parts)
        return content

    def __str__(self) -> str:
        content = self.signature()
        if sympy is not None:
            factor = sympy.nsimplify(self.factor)
            if factor == -1:
                content = f"-{content}"
            elif factor != 1:
                content = f"{factor} {content}"
        else:
            if self.factor == -1:
                content = f"-{content}"
            elif self.factor != 1:
                content = f"{self.factor} {content}"
        return content
