from collections import Counter
import math
from typing import Dict, Generator, List, Optional, Tuple, Union

from .operator import Operator
from .tensor import (
    SpinColorTensorType,
    QuarkFieldTensor,
    SpinGammaTensor,
    SpinProjectorTensor,
    ColorDeltaTensor,
    ColorEpsilonTensor,
)
from .adjacency import AdjacencyTerm
from .index import IndexMap

DEFAULT_MAX_PAIRINGS = 10000


class WickComplexityError(ValueError):
    """Raised when the combinatorial Wick pairing count exceeds the safety bound."""


class WickTerm:
    def __init__(
        self,
        factor: Union[int, float, complex],
        tensors: List[Union[QuarkFieldTensor, SpinColorTensorType]],
        *,
        max_pairings: int = DEFAULT_MAX_PAIRINGS,
        skip_same_point: bool = False,
    ) -> None:
        self.factor = factor
        self.tensors: List[SpinColorTensorType] = []
        self.quark_fields: List[QuarkFieldTensor] = []
        quark_map: Dict[int, int] = {}
        antiquark_map: Dict[int, int] = {}
        self.index_map = IndexMap()
        self.num_quark = 0
        self.num_antiquark = 0
        for tensor in reversed(tensors):
            if isinstance(tensor, QuarkFieldTensor):
                self.quark_fields.append(tensor)
                if not tensor.antiquark:
                    if id(tensor) in quark_map:
                        raise ValueError("quark fields should be unique")
                    quark_map[id(tensor)] = self.num_quark
                    self.index_map.set_spin(tensor.spin, f"α{self.num_quark}")
                    self.index_map.set_color(tensor.color, f"a{self.num_quark}")
                    self.num_quark += 1
                else:
                    if id(tensor) in antiquark_map:
                        raise ValueError("antiquark fields should be unique")
                    antiquark_map[id(tensor)] = self.num_antiquark
                    self.index_map.set_spin(tensor.spin, f"β{self.num_antiquark}")
                    self.index_map.set_color(tensor.color, f"b{self.num_antiquark}")
                    self.num_antiquark += 1
            else:
                self.tensors.append(tensor)
        if self.num_quark != self.num_antiquark:
            raise ValueError("number of quarks and antiquarks should be the same")

        # Validate flavor balance & enforce combinatorial pairing bound BEFORE recursion
        q_counts = Counter(q.flavor for q in self.quark_fields if not q.antiquark)
        qb_counts = Counter(q.flavor for q in self.quark_fields if q.antiquark)
        if q_counts != qb_counts:
            raise ValueError("unmatched quark found")

        self.pruned_same_point = False

        # Cross-location feasibility check when skip_same_point=True (Hall's condition for
        # complete bipartite graph minus same-location edges): for every flavor f and every
        # location loc, quarks(f, loc) <= antiquarks(f, != loc) AND antiquarks(f, loc) <= quarks(f, != loc).
        # Also detect whether same-point candidates exist (so disconnected_omitted is accurate).
        if skip_same_point:
            q_by_floc = Counter((q.flavor, q.location) for q in self.quark_fields if not q.antiquark)
            qb_by_floc = Counter((q.flavor, q.location) for q in self.quark_fields if q.antiquark)
            for (flav, loc), q_n in q_by_floc.items():
                if qb_by_floc.get((flav, loc), 0) > 0:
                    self.pruned_same_point = True
                if q_n > qb_counts[flav] - qb_by_floc.get((flav, loc), 0):
                    # Impossible to pair all quarks at `loc` with antiquarks at other locations
                    self.tensors = [self._map_tensor_index(tensor) for tensor in self.tensors]
                    self.adjacency_terms = []
                    return
            for (flav, loc), qb_n in qb_by_floc.items():
                if qb_n > q_counts[flav] - q_by_floc.get((flav, loc), 0):
                    self.tensors = [self._map_tensor_index(tensor) for tensor in self.tensors]
                    self.adjacency_terms = []
                    return

        estimated_pairings = 1
        for cnt in q_counts.values():
            estimated_pairings *= math.factorial(cnt)
            if max_pairings > 0 and estimated_pairings > max_pairings and not skip_same_point:
                raise WickComplexityError(
                    f"Wick contraction pairing count ({estimated_pairings}) exceeds safety limit "
                    f"({max_pairings}). Reduce repeated identical-flavor hadrons or raise max_pairings."
                )

        self.tensors = [self._map_tensor_index(tensor) for tensor in self.tensors]

        # Bound visited search nodes even when skip_same_point=True so dead branches can
        # NEVER trigger exponential recursion!
        node_budget = (
            max(max_pairings * max(self.num_quark, 1) * 4, 256) if max_pairings > 0 else 0
        )
        search_state = {"nodes": 0, "pruned": self.pruned_same_point}

        self.adjacency_terms: List[AdjacencyTerm] = []
        emitted = 0
        for pairs in self.pair_quark_antiquark(
            [],
            self.quark_fields,
            skip_same_point=skip_same_point,
            node_budget=node_budget,
            search_state=search_state,
        ):
            emitted += 1
            if max_pairings > 0 and emitted > max_pairings:
                raise WickComplexityError(
                    f"Wick contraction exceeded safety limit of {max_pairings} pairings."
                )
            adjacency = AdjacencyTerm(self.num_quark, self.factor, self.tensors)
            for sign, quark, antiquark in pairs:
                adjacency.factor *= sign
                row = quark_map[id(quark)]
                col = antiquark_map[id(antiquark)]
                adjacency.matrix[row][col].set(quark, antiquark)
            self.adjacency_terms.append(adjacency)
        self.pruned_same_point = bool(search_state["pruned"])

    def pair_quark_antiquark(
        self,
        pairs: List[Tuple[int, QuarkFieldTensor, QuarkFieldTensor]],
        quark_fields: List[QuarkFieldTensor],
        *,
        skip_same_point: bool = False,
        node_budget: int = 0,
        search_state: Optional[Dict[str, Union[int, bool]]] = None,
    ) -> Generator[List[Tuple[int, QuarkFieldTensor, QuarkFieldTensor]], None, None]:
        if search_state is not None:
            search_state["nodes"] = int(search_state["nodes"]) + 1
            if node_budget > 0 and int(search_state["nodes"]) > node_budget:
                raise WickComplexityError(
                    f"Wick contraction search exceeded node budget ({node_budget}) while pruning "
                    "disconnected diagrams. Reduce repeated identical-flavor hadrons or raise max_pairings."
                )
        if not quark_fields:
            yield list(pairs)
            return
        for quark_idx, quark in enumerate(quark_fields):
            if not quark.antiquark:
                break
        else:
            raise ValueError("unmatched antiquark found")
        found = False
        for antiquark_idx, antiquark in enumerate(quark_fields):
            if antiquark.antiquark and quark.flavor == antiquark.flavor:
                if skip_same_point and quark.location == antiquark.location:
                    if search_state is not None:
                        search_state["pruned"] = True
                    continue
                found = True
                distance = quark_idx - antiquark_idx
                distance = -distance if distance < 0 else distance - 1
                pairs.append(((-1) ** distance, quark, antiquark))
                yield from self.pair_quark_antiquark(
                    pairs,
                    [q for q in quark_fields if q is not quark and q is not antiquark],
                    skip_same_point=skip_same_point,
                    node_budget=node_budget,
                    search_state=search_state,
                )
                pairs.pop()
        if not found and not skip_same_point:
            raise ValueError("unmatched quark found")

    def _map_tensor_index(self, tensor):
        if isinstance(tensor, SpinGammaTensor):
            return SpinGammaTensor(
                tensor.gamma,
                self.index_map.getdefault_spin(tensor.left),
                self.index_map.getdefault_spin(tensor.right),
            )
        if isinstance(tensor, SpinProjectorTensor):
            return SpinProjectorTensor(
                tensor.factors,
                self.index_map.getdefault_spin(tensor.left),
                self.index_map.getdefault_spin(tensor.right),
            )
        if isinstance(tensor, ColorDeltaTensor):
            return ColorDeltaTensor(
                self.index_map.getdefault_color(tensor.left),
                self.index_map.getdefault_color(tensor.right),
            )
        if isinstance(tensor, ColorEpsilonTensor):
            return ColorEpsilonTensor(
                self.index_map.getdefault_color(tensor.left),
                self.index_map.getdefault_color(tensor.middle),
                self.index_map.getdefault_color(tensor.right),
            )
        return tensor


class Correlator:
    def __init__(
        self,
        operator: Operator,
        *,
        max_pairings: int = DEFAULT_MAX_PAIRINGS,
        skip_same_point: bool = False,
    ) -> None:
        self.operator = operator
        self.terms: List[AdjacencyTerm] = []
        self.pruned_disconnected: bool = False
        for term in self.operator.terms:
            factor, tensors = term.to_tensor()
            wick_term = WickTerm(
                factor,
                tensors,
                max_pairings=max_pairings,
                skip_same_point=skip_same_point,
            )
            if wick_term.pruned_same_point:
                self.pruned_disconnected = True
            self.terms.extend(wick_term.adjacency_terms)

    def simplify(self, degenerate: bool = False, order: Optional[List[str]] = None):
        combined = {}
        for term in self.terms:
            term.simplify(degenerate, order)
            key = term.signature()
            if key in combined:
                combined[key].factor += term.factor
            else:
                combined[key] = term
        self.terms = [term for term in combined.values() if term.factor != 0]

    def __str__(self):
        if not self.terms:
            return "0"
        parts = []
        for i, term in enumerate(self.terms):
            text = str(term)
            if i == 0:
                parts.append(text)
            elif text.startswith("-"):
                parts.append(f"- {text[1:]}")
            else:
                parts.append(f"+ {text}")
        return " ".join(parts)
