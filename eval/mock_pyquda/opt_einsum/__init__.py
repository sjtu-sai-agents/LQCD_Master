"""Full-featured CuPy-aware opt_einsum implementation for mock PyQUDA.

Supports:
- String subscripts ("ij,jk->ik", ellipses "...") AND interleaved integer labels (including labels >= 52!)
- `contract_path(..., shapes=True, optimize=..., memory_limit=...)`
- Genuine subset-DP planner for `optimize="dp"` / `"optimal"` (up to 12 operands, honoring `memory_limit`)
  plus memory-aware greedy planner for larger networks
- Reusable `contract_expression(..., constants=...)` accepting bound constant arrays and validating
  non-constant operand shapes on every call
- Exact preservation of mock `cupy.ndarray` device semantics
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import cupy as cp

_ASCII_SYMBOLS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

_SUPPORTED_STR_OPTIMIZERS = {
    "greedy",
    "optimal",
    "auto",
    "auto-hq",
    "dp",
    "branch-all",
    "branch-2",
    "branch-1",
    "random-greedy",
    "random-greedy-128",
}


def _prod(vals: Sequence[int]) -> int:
    out = 1
    for v in vals:
        out *= int(v)
    return out


def _expand_str_sub(sub: str, ndim: int, ell_labels: Tuple[str, ...]) -> Tuple[Any, ...]:
    s = "".join(sub.split())
    if "..." in s:
        parts = s.split("...")
        if len(parts) != 2:
            raise ValueError(f"Multiple ellipses in subscript {sub!r}")
        left = tuple(parts[0])
        right = tuple(parts[1])
        ell_len = ndim - len(left) - len(right)
        if ell_len < 0:
            raise ValueError(f"Subscript {sub!r} has more indices than operand ndim={ndim}")
        return left + ell_labels[len(ell_labels) - ell_len :] + right
    if len(s) != ndim:
        raise ValueError(f"Subscript {sub!r} length {len(s)} != operand ndim={ndim}")
    return tuple(s)


def _expand_interleaved_sub(sub: Sequence[Any], ndim: int, ell_labels: Tuple[Any, ...]) -> Tuple[Any, ...]:
    items = list(sub)
    if Ellipsis in items:
        idx = items.index(Ellipsis)
        if items.count(Ellipsis) > 1:
            raise ValueError(f"Multiple Ellipsis markers in subscript {sub!r}")
        left = tuple(items[:idx])
        right = tuple(items[idx + 1 :])
        ell_len = ndim - len(left) - len(right)
        if ell_len < 0:
            raise ValueError(f"Subscript {sub!r} has more indices than operand ndim={ndim}")
        return left + ell_labels[len(ell_labels) - ell_len :] + right
    if len(items) != ndim:
        raise ValueError(f"Subscript {sub!r} length {len(items)} != operand ndim={ndim}")
    return tuple(items)


def _parse_einsum_input(
    operands: Tuple[Any, ...],
    *,
    shapes_mode: bool = False,
) -> Tuple[List[Tuple[Any, ...]], Tuple[Any, ...], List[Optional[np.ndarray]], List[Tuple[int, ...]], Dict[Any, int], bool]:
    """Parse string or interleaved opt_einsum input into canonical label tuples, arrays, shapes, and dim map."""
    if not operands:
        raise ValueError("opt_einsum requires subscripts and at least one operand")

    has_cupy = False
    raw_arrays: List[Optional[np.ndarray]] = []
    op_shapes: List[Tuple[int, ...]] = []

    if isinstance(operands[0], str):
        subscripts = operands[0]
        ops = list(operands[1:])
        if not ops:
            raise ValueError("opt_einsum requires at least one operand")
        for op in ops:
            if shapes_mode and isinstance(op, (tuple, list)) and all(isinstance(d, (int, np.integer)) for d in op):
                raw_arrays.append(None)
                op_shapes.append(tuple(int(d) for d in op))
            else:
                if isinstance(op, cp.ndarray):
                    has_cupy = True
                    arr = op._data
                else:
                    arr = np.asarray(op)
                raw_arrays.append(arr)
                op_shapes.append(tuple(int(d) for d in arr.shape))

        clean = "".join(subscripts.split())
        if "->" in clean:
            lhs, rhs = clean.split("->", 1)
            explicit_out = True
        else:
            lhs, rhs = clean, ""
            explicit_out = False
        in_parts = lhs.split(",")
        if len(in_parts) != len(op_shapes):
            raise ValueError(f"Number of subscripts ({len(in_parts)}) != number of operands ({len(op_shapes)})")

        # Determine broadcast ellipsis rank
        max_ell = 0
        for part, shp in zip(in_parts, op_shapes):
            if "..." in part:
                ell_len = len(shp) - (len(part) - 3)
                if ell_len < 0:
                    raise ValueError(f"Subscript {part!r} exceeds operand rank {len(shp)}")
                max_ell = max(max_ell, ell_len)
        ell_labels = tuple(("__ell__", i) for i in range(max_ell))
        input_subs = [_expand_str_sub(p, len(shp), ell_labels) for p, shp in zip(in_parts, op_shapes)]

        if explicit_out:
            if "..." in rhs:
                rparts = rhs.split("...")
                if len(rparts) != 2:
                    raise ValueError(f"Multiple ellipses in output subscript {rhs!r}")
                output_sub: Tuple[Any, ...] = tuple(rparts[0]) + ell_labels + tuple(rparts[1])
            else:
                output_sub = tuple(rhs)
        else:
            counts: Counter = Counter()
            for s in input_subs:
                counts.update(s)
            non_ell = sorted(lbl for lbl, cnt in counts.items() if cnt == 1 and not isinstance(lbl, tuple))
            output_sub = ell_labels + tuple(non_ell)
    else:
        # Interleaved format: op0, sub0, op1, sub1, ..., [out_sub]
        n_args = len(operands)
        if n_args < 2:
            raise ValueError("Interleaved einsum requires at least (operand, subscript)")
        if n_args % 2 == 1:
            explicit_out = True
            raw_out_sub = operands[-1]
            pair_args = operands[:-1]
        else:
            explicit_out = False
            raw_out_sub = None
            pair_args = operands

        raw_in_subs: List[Sequence[Any]] = []
        for idx in range(0, len(pair_args), 2):
            op = pair_args[idx]
            sub = pair_args[idx + 1]
            if shapes_mode and isinstance(op, (tuple, list)) and all(isinstance(d, (int, np.integer)) for d in op):
                raw_arrays.append(None)
                op_shapes.append(tuple(int(d) for d in op))
            else:
                if isinstance(op, cp.ndarray):
                    has_cupy = True
                    arr = op._data
                else:
                    arr = np.asarray(op)
                raw_arrays.append(arr)
                op_shapes.append(tuple(int(d) for d in arr.shape))
            raw_in_subs.append(list(sub))

        max_ell = 0
        for sub, shp in zip(raw_in_subs, op_shapes):
            if Ellipsis in sub:
                ell_len = len(shp) - (len(sub) - 1)
                if ell_len < 0:
                    raise ValueError(f"Subscript {sub!r} exceeds operand rank {len(shp)}")
                max_ell = max(max_ell, ell_len)
        ell_labels = tuple(("__ell__", i) for i in range(max_ell))
        input_subs = [_expand_interleaved_sub(sub, len(shp), ell_labels) for sub, shp in zip(raw_in_subs, op_shapes)]

        if explicit_out:
            assert raw_out_sub is not None
            items = list(raw_out_sub)
            if Ellipsis in items:
                eidx = items.index(Ellipsis)
                output_sub = tuple(items[:eidx]) + ell_labels + tuple(items[eidx + 1 :])
            else:
                output_sub = tuple(items)
        else:
            counts = Counter()
            for s in input_subs:
                counts.update(s)
            non_ell_items = [lbl for lbl, cnt in counts.items() if cnt == 1 and not isinstance(lbl, tuple)]
            non_ell_sorted = sorted(non_ell_items, key=lambda x: (str(type(x)), x))
            output_sub = ell_labels + tuple(non_ell_sorted)

    # Validate & build dimension size map (supporting broadcast dim=1)
    dim_sizes: Dict[Any, int] = {}
    for sub, shp in zip(input_subs, op_shapes):
        for lbl, dim in zip(sub, shp):
            prev = dim_sizes.get(lbl)
            if prev is None or prev == 1:
                dim_sizes[lbl] = dim
            elif dim != 1 and dim != prev:
                raise ValueError(f"Dimension mismatch for index {lbl!r}: {prev} vs {dim}")

    return input_subs, output_sub, raw_arrays, op_shapes, dim_sizes, has_cupy


def _resolve_memory_limit(memory_limit: Any, op_shapes: Sequence[Tuple[int, ...]]) -> Optional[int]:
    if memory_limit is None:
        return None
    if isinstance(memory_limit, str):
        if memory_limit == "max_input":
            return max((_prod(s) for s in op_shapes), default=1)
        raise ValueError(f"Unsupported memory_limit value: {memory_limit!r}")
    lim = int(memory_limit)
    if lim < 0:
        return None
    return lim


def _subset_result_labels(
    sub_a: FrozenSet[Any],
    sub_b: FrozenSet[Any],
    remaining_needed: FrozenSet[Any],
) -> FrozenSet[Any]:
    return (sub_a | sub_b) & remaining_needed


def _pair_flop_and_size(
    sub_a: FrozenSet[Any],
    sub_b: FrozenSet[Any],
    out_set: FrozenSet[Any],
    dim_sizes: Dict[Any, int],
) -> Tuple[int, int]:
    all_lbls = sub_a | sub_b
    cost = _prod([dim_sizes.get(l, 1) for l in all_lbls])
    out_size = _prod([dim_sizes.get(l, 1) for l in out_set])
    return cost, out_size


def _dp_contraction_path(
    input_subs: Sequence[Tuple[Any, ...]],
    output_sub: Tuple[Any, ...],
    dim_sizes: Dict[Any, int],
    mem_limit: Optional[int],
) -> List[Tuple[int, ...]]:
    """Exact subset-DP contraction tree planner honoring `memory_limit` (for N <= 12)."""
    n = len(input_subs)
    if n <= 1:
        return [(0,)] if n == 1 else []

    out_set: FrozenSet[Any] = frozenset(output_sub)
    leaf_sets: List[FrozenSet[Any]] = [frozenset(s) for s in input_subs]
    full_mask = (1 << n) - 1

    # Precompute union of labels in every subset and its complement
    union_sub: List[FrozenSet[Any]] = [frozenset()] * (1 << n)
    for mask in range(1, 1 << n):
        lsb = mask & -mask
        idx = lsb.bit_length() - 1
        union_sub[mask] = union_sub[mask ^ lsb] | leaf_sets[idx]

    # Required labels surviving outside subset `mask`
    keep_labels: List[FrozenSet[Any]] = [frozenset()] * (1 << n)
    for mask in range(1, 1 << n):
        comp = full_mask ^ mask
        keep_labels[mask] = union_sub[mask] & (union_sub[comp] | out_set)

    INF = float("inf")
    dp_cost: List[float] = [INF] * (1 << n)
    dp_split: List[Optional[Tuple[int, int]]] = [None] * (1 << n)
    for i in range(n):
        dp_cost[1 << i] = 0.0

    # Group masks by popcount for clean bottom-up DP
    by_size: List[List[int]] = [[] for _ in range(n + 1)]
    for mask in range(1, 1 << n):
        by_size[bin(mask).count("1")].append(mask)

    for sz in range(2, n + 1):
        for mask in by_size[sz]:
            # Check memory limit on non-final intermediate outputs
            out_lbls = keep_labels[mask]
            out_elems = _prod([dim_sizes.get(l, 1) for l in out_lbls])
            if mem_limit is not None and mask != full_mask and out_elems > mem_limit:
                continue

            best_c = INF
            best_ab: Optional[Tuple[int, int]] = None
            # Enumerate proper non-empty submasks (symmetrically, a < b)
            sub = (mask - 1) & mask
            while sub > 0:
                other = mask ^ sub
                if sub < other and dp_cost[sub] < INF and dp_cost[other] < INF:
                    # Flop cost = product of union of active labels of both sub-results
                    all_lbls = keep_labels[sub] | keep_labels[other]
                    step_flops = float(_prod([dim_sizes.get(l, 1) for l in all_lbls]))
                    # Slightly prefer contracting shared indices when flops tie
                    cand = dp_cost[sub] + dp_cost[other] + step_flops
                    if cand < best_c:
                        best_c = cand
                        best_ab = (sub, other)
                sub = (sub - 1) & mask
            dp_cost[mask] = best_c
            dp_split[mask] = best_ab

    if dp_split[full_mask] is None:
        # Memory limit was too tight to allow any DP tree -> relax to greedy respecting memory_limit best-effort
        return _greedy_contraction_path(input_subs, output_sub, dim_sizes, mem_limit)

    # Convert binary tree splits into linear opt_einsum contraction list `[(i, j), ...]`
    active_masks: List[int] = [1 << i for i in range(n)]
    path: List[Tuple[int, ...]] = []

    def emit(mask: int) -> None:
        if bin(mask).count("1") == 1:
            return
        sp = dp_split[mask]
        assert sp is not None
        a, b = sp
        emit(a)
        emit(b)
        ia = active_masks.index(a)
        ib = active_masks.index(b)
        i_lo, i_hi = (ia, ib) if ia < ib else (ib, ia)
        path.append((i_lo, i_hi))
        active_masks.pop(i_hi)
        active_masks.pop(i_lo)
        active_masks.append(mask)

    emit(full_mask)
    return path


def _greedy_contraction_path(
    input_subs: Sequence[Tuple[Any, ...]],
    output_sub: Tuple[Any, ...],
    dim_sizes: Dict[Any, int],
    mem_limit: Optional[int],
) -> List[Tuple[int, ...]]:
    """Memory-limit-aware greedy contraction planner for any number of operands."""
    n = len(input_subs)
    if n <= 1:
        return [(0,)] if n == 1 else []

    out_set: FrozenSet[Any] = frozenset(output_sub)
    active: List[FrozenSet[Any]] = [frozenset(s) for s in input_subs]
    path: List[Tuple[int, ...]] = []

    while len(active) > 1:
        k = len(active)
        best_pair: Optional[Tuple[int, int]] = None
        best_key: Optional[Tuple[int, int, int]] = None
        best_out: FrozenSet[Any] = frozenset()

        for i in range(k):
            for j in range(i + 1, k):
                rem: Set[Any] = set(out_set)
                for m in range(k):
                    if m != i and m != j:
                        rem.update(active[m])
                cand_out = (active[i] | active[j]) & rem
                flops, out_sz = _pair_flop_and_size(active[i], active[j], cand_out, dim_sizes)
                over_mem = 1 if (mem_limit is not None and k > 2 and out_sz > mem_limit) else 0
                in_sz = _prod([dim_sizes.get(l, 1) for l in active[i]]) + _prod(
                    [dim_sizes.get(l, 1) for l in active[j]]
                )
                key = (over_mem, out_sz - in_sz, flops)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (i, j)
                    best_out = frozenset(cand_out)

        assert best_pair is not None
        i, j = best_pair
        path.append((i, j))
        active.pop(j)
        active.pop(i)
        active.append(best_out)

    return path


def _plan_path(
    input_subs: Sequence[Tuple[Any, ...]],
    output_sub: Tuple[Any, ...],
    op_shapes: Sequence[Tuple[int, ...]],
    dim_sizes: Dict[Any, int],
    optimize: Any,
    memory_limit: Any,
) -> List[Tuple[int, ...]]:
    n = len(input_subs)
    if n <= 1:
        return [(0,)] if n == 1 else []

    if isinstance(optimize, (list, tuple)):
        steps = list(optimize[1:]) if (optimize and optimize[0] == "einsum_path") else list(optimize)
        return [tuple(int(i) for i in step) for step in steps]

    mem_lim = _resolve_memory_limit(memory_limit, op_shapes)
    if isinstance(optimize, bool):
        if not optimize:
            return [tuple(range(n))]
        return _greedy_contraction_path(input_subs, output_sub, dim_sizes, mem_lim)

    if isinstance(optimize, str):
        key = optimize.strip().lower()
        if key not in _SUPPORTED_STR_OPTIMIZERS:
            raise KeyError(f"Unsupported opt_einsum optimize strategy: {optimize!r}")
        if key in ("dp", "optimal", "branch-all", "branch-2", "auto-hq") and n <= 12:
            return _dp_contraction_path(input_subs, output_sub, dim_sizes, mem_lim)
        if key == "auto" and n <= 8:
            return _dp_contraction_path(input_subs, output_sub, dim_sizes, mem_lim)
        return _greedy_contraction_path(input_subs, output_sub, dim_sizes, mem_lim)

    raise TypeError(f"Unsupported optimize argument: {optimize!r}")


def _einsum_step_arbitrary_labels(
    arrays: Sequence[np.ndarray],
    subs: Sequence[Tuple[Any, ...]],
    out_sub: Tuple[Any, ...],
) -> np.ndarray:
    """Execute one contraction step supporting arbitrary labels (including ints >= 52)."""
    unique_labels: List[Any] = []
    seen: Set[Any] = set()
    for s in subs:
        for lbl in s:
            if lbl not in seen:
                seen.add(lbl)
                unique_labels.append(lbl)
    for lbl in out_sub:
        if lbl not in seen:
            seen.add(lbl)
            unique_labels.append(lbl)

    if len(unique_labels) <= len(_ASCII_SYMBOLS):
        lmap = {lbl: _ASCII_SYMBOLS[i] for i, lbl in enumerate(unique_labels)}
        in_str = ",".join("".join(lmap[lbl] for lbl in s) for s in subs)
        out_str = "".join(lmap[lbl] for lbl in out_sub)
        return np.asarray(np.einsum(f"{in_str}->{out_str}", *arrays, optimize=False))

    # Fallback for >52 unique labels in a single pairwise step: reduce sequentially via tensordot/trace
    if len(arrays) == 2:
        a, b = arrays[0], arrays[1]
        sa, sb = list(subs[0]), list(subs[1])
        # First collapse internal traces/diagonals on each operand if possible
        contract_lbls = [l for l in set(sa) & set(sb) if l not in out_sub and sa.count(l) == 1 and sb.count(l) == 1]
        ax_a = [sa.index(l) for l in contract_lbls]
        ax_b = [sb.index(l) for l in contract_lbls]
        res = np.tensordot(a, b, axes=(ax_a, ax_b))
        rem_sub = tuple([l for l in sa if l not in contract_lbls] + [l for l in sb if l not in contract_lbls])
        return _einsum_step_arbitrary_labels([res], [rem_sub], out_sub)

    raise ValueError(f"Single contraction step exceeds 52 unique labels ({len(unique_labels)})")


def _execute_path(
    arrays: Sequence[np.ndarray],
    input_subs: Sequence[Tuple[Any, ...]],
    output_sub: Tuple[Any, ...],
    path: Sequence[Tuple[int, ...]],
) -> np.ndarray:
    """Execute a planned contraction path step-by-step on arbitrary label sets."""
    cur_arrs: List[np.ndarray] = list(arrays)
    cur_subs: List[Tuple[Any, ...]] = list(input_subs)
    out_set = set(output_sub)

    for step_idx, indices in enumerate(path):
        is_last = step_idx == len(path) - 1
        step_arrs = [cur_arrs[i] for i in indices]
        step_subs = [cur_subs[i] for i in indices]

        for idx in sorted(indices, reverse=True):
            cur_arrs.pop(idx)
            cur_subs.pop(idx)

        if is_last and not cur_arrs:
            step_out = output_sub
        else:
            needed: Set[Any] = set(out_set)
            for s in cur_subs:
                needed.update(s)
            ordered: List[Any] = []
            seen: Set[Any] = set()
            for s in step_subs:
                for lbl in s:
                    if lbl in needed and lbl not in seen:
                        seen.add(lbl)
                        ordered.append(lbl)
            step_out = tuple(ordered)

        res = _einsum_step_arbitrary_labels(step_arrs, step_subs, step_out)
        cur_arrs.append(res)
        cur_subs.append(step_out)

    assert len(cur_arrs) == 1
    if cur_subs[0] != output_sub:
        return _einsum_step_arbitrary_labels([cur_arrs[0]], [cur_subs[0]], output_sub)
    return cur_arrs[0]


@dataclass
class PathInfo:
    """opt_einsum-compatible PathInfo summary."""

    contraction_list: List[Tuple[int, ...]]
    input_subscripts: str
    output_subscript: str
    np_info: str

    def __str__(self) -> str:
        return self.np_info


def contract_path(*operands: Any, **kwargs: Any) -> Tuple[List[Tuple[int, ...]], PathInfo]:
    """Compute opt_einsum-style contraction path `(path, PathInfo)` supporting `shapes=True` and `memory_limit`."""
    optimize = kwargs.pop("optimize", "greedy")
    shapes_mode = bool(kwargs.pop("shapes", False))
    memory_limit = kwargs.pop("memory_limit", None)
    kwargs.pop("einsum_call", None)
    kwargs.pop("use_blas", None)

    input_subs, output_sub, _arrays, op_shapes, dim_sizes, _has_cp = _parse_einsum_input(
        operands, shapes_mode=shapes_mode
    )
    path = _plan_path(input_subs, output_sub, op_shapes, dim_sizes, optimize, memory_limit)

    in_sub = ",".join("".join(str(x) for x in s) for s in input_subs)
    out_sub = "".join(str(x) for x in output_sub)
    summary = f"  Complete contraction:  {in_sub}->{out_sub}\n  Contraction path:      {path}\n"
    return path, PathInfo(path, in_sub, out_sub, summary)


def contract(*operands: Any, **kwargs: Any) -> Any:
    """Drop-in replacement for opt_einsum.contract supporting mock cupy.ndarray, labels >= 52, and optimize='dp'."""
    backend = kwargs.pop("backend", None)
    memory_limit = kwargs.pop("memory_limit", None)
    kwargs.pop("use_blas", None)
    optimize = kwargs.pop("optimize", True)

    input_subs, output_sub, raw_arrays, op_shapes, dim_sizes, has_cupy = _parse_einsum_input(
        operands, shapes_mode=False
    )
    arrays = [a for a in raw_arrays if a is not None]
    path = _plan_path(input_subs, output_sub, op_shapes, dim_sizes, optimize, memory_limit)

    # For unoptimized multi-operand contraction with >52 labels, fold pairwise left-to-right cleanly
    if len(path) == 1 and len(path[0]) > 2:
        all_lbls = set(output_sub)
        for s in input_subs:
            all_lbls.update(s)
        if len(all_lbls) > len(_ASCII_SYMBOLS):
            path = [(0, 1)] * (len(arrays) - 1)

    res = _execute_path(arrays, input_subs, output_sub, path)
    if backend == "cupy" or (backend is None and has_cupy):
        return cp._from_numpy(np.asarray(res))
    return res


class ContractExpression:
    """Reusable pre-planned contraction expression supporting constants, labels >= 52, and shape validation."""

    def __init__(
        self,
        subscripts: str,
        shapes_or_constants: Sequence[Any],
        *,
        optimize: Any = "greedy",
        constants: Optional[Sequence[int]] = None,
        memory_limit: Any = None,
    ) -> None:
        self.subscripts = subscripts
        self.optimize = optimize
        self.memory_limit = memory_limit
        self.constants_indices: Set[int] = {int(i) for i in (constants or ())}
        self.constant_arrays: Dict[int, np.ndarray] = {}
        self.constant_has_cupy: bool = False
        self.all_shapes: List[Tuple[int, ...]] = []
        self.variable_indices: List[int] = []
        self.expected_var_shapes: List[Tuple[int, ...]] = []

        for idx, item in enumerate(shapes_or_constants):
            if idx in self.constants_indices:
                if isinstance(item, cp.ndarray):
                    self.constant_has_cupy = True
                    arr = item._data.copy()
                else:
                    arr = np.array(item, copy=True)
                self.constant_arrays[idx] = arr
                self.all_shapes.append(tuple(int(d) for d in arr.shape))
            else:
                if not isinstance(item, (tuple, list)):
                    raise TypeError(
                        f"Non-constant operand {idx} to contract_expression must be a shape tuple, got {type(item).__name__}"
                    )
                shp = tuple(int(d) for d in item)
                self.all_shapes.append(shp)
                self.variable_indices.append(idx)
                self.expected_var_shapes.append(shp)

        self.input_subs, self.output_sub, _raw, _shps, self.dim_sizes, _ = _parse_einsum_input(
            (subscripts, *self.all_shapes), shapes_mode=True
        )
        self.path = _plan_path(
            self.input_subs,
            self.output_sub,
            self.all_shapes,
            self.dim_sizes,
            optimize,
            memory_limit,
        )
        self.path_info = PathInfo(
            self.path,
            ",".join("".join(str(x) for x in s) for s in self.input_subs),
            "".join(str(x) for x in self.output_sub),
            f"ContractExpression({subscripts!r}, path={self.path})",
        )

    def __call__(self, *operands: Any, backend: Optional[str] = None, **kwargs: Any) -> Any:
        if len(operands) != len(self.variable_indices):
            raise ValueError(
                f"ContractExpression expected {len(self.variable_indices)} non-constant operand(s), got {len(operands)}"
            )
        has_cupy = self.constant_has_cupy
        full_arrays: List[Optional[np.ndarray]] = [None] * len(self.all_shapes)
        for c_idx, c_arr in self.constant_arrays.items():
            full_arrays[c_idx] = c_arr
        for op, v_idx, exp_shp in zip(operands, self.variable_indices, self.expected_var_shapes):
            if isinstance(op, cp.ndarray):
                has_cupy = True
                arr = op._data
            else:
                arr = np.asarray(op)
            if tuple(arr.shape) != exp_shp:
                raise ValueError(
                    f"ContractExpression operand for position {v_idx} shape {tuple(arr.shape)} != expected {exp_shp}"
                )
            full_arrays[v_idx] = arr

        arrays = [a for a in full_arrays if a is not None]
        res = _execute_path(arrays, self.input_subs, self.output_sub, self.path)
        if backend == "cupy" or (backend is None and has_cupy):
            return cp._from_numpy(np.asarray(res))
        return res


def contract_expression(
    subscripts: str,
    *shapes: Any,
    optimize: Any = "greedy",
    constants: Optional[Sequence[int]] = None,
    memory_limit: Any = None,
    **kwargs: Any,
) -> ContractExpression:
    """Build a reusable ContractExpression supporting `constants`, `memory_limit`, and shape validation."""
    return ContractExpression(
        subscripts,
        shapes,
        optimize=optimize,
        constants=constants,
        memory_limit=memory_limit,
    )
