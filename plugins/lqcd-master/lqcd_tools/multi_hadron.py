"""Multi-hadron 2-point correlation function Wick contraction & PyQUDA code generator.

Mathematical & implementation invariants:
  1. Source adjoint Grassmann ordering: builds the full source product
     `O_src = O_1 * O_2 * ... * O_n` in declared order and calls `.adjoint()` ONCE
     on the entire product when `conj_source=True` so `(B_1 B_2)^dag = B_2^dag B_1^dag`
     preserves the exact Grassmann sign `(-1)^(3*3) = -1`!
  2. Collision-free einsum labeling:
     - Uses `ColorEinsumIndex` alphabet excluding `w, t, z, y, x` (zero collision
       with PyQUDA lattice prefix `wtzyx` and output `->t`).
     - Automatically switches to `opt_einsum` interleaved integer labels
       `contract(op0, (i0, ...), op1, (...), (1,))` whenever a term exceeds 21 color
       or 26 spin indices (e.g. 4+ baryon systems!).
  3. Disconnected source vs sink loops:
     - Sink self-loops (`propag_<f>_x_x`) vary over the sink lattice site `wtzyx`
       (`prop_<f>_x_x.data`, shape `(2, Lt, Lz, Ly, Lx//2, 4, 4, 3, 3)`).
     - Fixed source self-loops (`propag_<f>_y_y`) are evaluated at the FIXED source
       coordinate `y` (`prop_<f>_y_y`, shape `(4, 4, 3, 3)` with NO `wtzyx` lattice
       axes!), preventing identification of the fixed source site with the running sink site.
  4. Strict external spin validation: rejects mismatched sink/source baryon spin counts
     instead of silently dropping unpaired indices.
  5. Strict validation of `specs`, `source_specs`, `out_name`, `diquark_gamma`, `c_gamma`,
     Fermi statistics, and bounded Wick pairing complexity.
  6. Never silently skips OOM topologies; never writes files to `os.getcwd()`.
"""

from __future__ import annotations

from typing import Any

from .gamma import (
    BASIS_VAR_INFO,
    basis_def_lines,
    flavor_prop_var,
    normalize_flavor,
    parse_gamma,
    sanitize_comment_label,
)
from .wicklib.correlator import Correlator, DEFAULT_MAX_PAIRINGS, WickComplexityError
from .wicklib.index import ColorIndex, SpinIndex
from .wicklib.operator import Diquark, Quark, QuarkBilinear, SpinProjector
from .wicklib.quark import QuarkField
from .wicklib.tensor import SpinProjectorTensor

_LATTICE_AXES = (0, 1, 2, 3, 4)  # (w, t, z, y, x); output time axis = 1


_MESON_SPEC_KEYS = frozenset({"type", "flavors", "gamma"})
_BARYON_SPEC_KEYS = frozenset({"type", "flavors", "diquark_gamma", "c_gamma", "projector"})


def _build_single_hadron(spec: dict[str, Any], location: str):
    if not isinstance(spec, dict):
        raise ValueError(f"Each hadron spec must be a dict, got {type(spec).__name__}")
    htype = str(spec.get("type", "")).strip().lower()
    flavors = spec.get("flavors")
    if not isinstance(flavors, (list, tuple)):
        raise ValueError(f"Hadron spec missing 'flavors' list: {spec!r}")

    if htype == "meson":
        extra_keys = sorted(set(spec.keys()) - _MESON_SPEC_KEYS)
        if extra_keys:
            raise ValueError(
                f"Unknown key(s) in meson spec: {extra_keys}. Allowed keys: {sorted(_MESON_SPEC_KEYS)}."
            )
        if len(flavors) != 2:
            raise ValueError(f"Meson spec requires exactly 2 flavors [antiquark, quark], got {flavors!r}")
        anti = normalize_flavor(str(flavors[0]), field_name="meson antiquark")
        q = normalize_flavor(str(flavors[1]), field_name="meson quark")
        g_spec = parse_gamma(str(spec.get("gamma", "gamma5")))
        w = QuarkBilinear(QuarkField(anti), QuarkField(q), g_spec.gamma).at(location)
        return w, None, None

    if htype in ("baryon", "antibaryon"):
        extra_keys = sorted(set(spec.keys()) - _BARYON_SPEC_KEYS)
        if extra_keys:
            raise ValueError(
                f"Unknown key(s) in {htype} spec: {extra_keys}. Allowed keys: {sorted(_BARYON_SPEC_KEYS)}."
            )
        if len(flavors) != 3:
            raise ValueError(f"Baryon spec requires exactly 3 flavors [a, b, c], got {flavors!r}")
        qa = normalize_flavor(str(flavors[0]), field_name="baryon quark_a")
        qb = normalize_flavor(str(flavors[1]), field_name="baryon quark_b")
        qc = normalize_flavor(str(flavors[2]), field_name="baryon quark_c")
        dg_spec = parse_gamma(str(spec.get("diquark_gamma", "Cg5")))
        cg_spec = parse_gamma(str(spec.get("c_gamma", "I4")))
        if qa == qb and dg_spec.is_antisymmetric:
            raise ValueError(
                f"Identical-flavor diquark ({qa}, {qb}) with antisymmetric diquark_gamma={dg_spec.raw!r} "
                "vanishes identically by Fermi statistics; use 'Cg1' (C@gamma_x)."
            )
        proj_raw = spec.get("projector", "P_plus")
        if not isinstance(proj_raw, str):
            raise ValueError(f"Baryon projector must be 'P_plus' or 'P_minus', got {proj_raw!r}.")
        proj = proj_raw.strip()
        if proj not in ("P_plus", "P_minus"):
            raise ValueError(f"Unknown baryon projector {proj!r}; expected 'P_plus' or 'P_minus'.")
        ci = ColorIndex.new()
        si = SpinIndex.new()
        w = (
            Diquark(QuarkField(qa), QuarkField(qb), dg_spec.gamma).at(location, ci)
            * Quark(QuarkField(qc), cg_spec.gamma).at(location, si, ci)
        )
        return w, si, proj

    raise ValueError(
        f"Unknown hadron type {htype!r} in spec {spec!r}. Supported: 'meson', 'baryon', 'antibaryon'."
    )


def _is_disconnected(ops: list[str]) -> bool:
    for op in ops:
        if op.startswith("propag_"):
            base = op[:-7] if op.endswith(".conj()") else op
            parts = base.split("_")
            if len(parts) >= 4 and parts[2] == parts[3]:
                return True
    return False


def _proj_kind_from_factors(factors: list[Any]) -> str:
    f0 = factors[0].real if isinstance(factors[0], complex) else float(factors[0])
    f8 = factors[8].real if isinstance(factors[8], complex) else float(factors[8])
    if abs(f0 - 0.5) < 1e-12 and abs(f8 - 0.5) < 1e-12:
        return "P_plus"
    if abs(f0 - 0.5) < 1e-12 and abs(f8 + 0.5) < 1e-12:
        return "P_minus"
    raise ValueError(f"Unsupported simplified SpinProjector factors: {factors!r}")


def _map_propag_operand(op: str, sink_loops: set[str], source_loops: set[str]) -> tuple[str, bool]:
    """Map wicklib `propag_...` operand -> (PyQUDA expression, has_lattice_axes)."""
    is_conj = op.endswith(".conj()")
    base = op[:-7] if is_conj else op
    parts = base.split("_")
    flav = parts[1]
    snk_loc, src_loc = parts[2], parts[3]
    pbase = flavor_prop_var(flav)
    if snk_loc == src_loc:
        if snk_loc == "y":
            # Fixed source-point loop: (4, 4, 3, 3) matrix at fixed coordinate y (NO wtzyx!)
            var_name = f"{pbase}_y_y"
            source_loops.add(var_name)
            return (f"{var_name}.conj()" if is_conj else var_name), False
        # Running sink-site loop: full lattice field over wtzyx
        var_name = f"{pbase}_{snk_loc}_{src_loc}"
        sink_loops.add(var_name)
        return (f"{var_name}.data.conj()" if is_conj else f"{var_name}.data"), True
    return (f"{pbase}.data.conj()" if is_conj else f"{pbase}.data"), True


def generate_multi_hadron_2pt(
    specs: list[dict[str, Any]],
    out_name: str = "multi_hadron",
    *,
    source_specs: list[dict[str, Any]] | None = None,
    conj_source: bool = True,
    connected_only: bool = False,
    max_pairings: int = DEFAULT_MAX_PAIRINGS,
) -> dict[str, Any]:
    """Generate validated PyQUDA code for a multi-hadron 2pt correlator."""
    if not isinstance(specs, list) or not specs:
        return {
            "ok": False,
            "error": "multi_hadron_2pt requires a non-empty 'specs' list.",
        }
    if source_specs is not None:
        if not isinstance(source_specs, list) or not source_specs:
            return {
                "ok": False,
                "error": "multi_hadron_2pt 'source_specs', when provided, must be a non-empty list.",
            }
    try:
        clean_out_name = sanitize_comment_label(out_name, field_name="out_name")
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    sink_specs = specs
    src_specs = source_specs if source_specs is not None else specs

    try:
        sink_parts = []
        sink_spins: list[tuple[SpinIndex, str, str]] = []
        for sp in sink_specs:
            w, si, proj = _build_single_hadron(sp, "x")
            htype = str(sp.get("type", "")).strip().lower()
            if htype == "antibaryon":
                w = w.adjoint()
            sink_parts.append(w)
            if si is not None and proj is not None:
                sink_spins.append((si, proj, htype))

        src_parts = []
        src_spins: list[tuple[SpinIndex, str]] = []
        for sp in src_specs:
            w, si, _ = _build_single_hadron(sp, "y")
            htype = str(sp.get("type", "")).strip().lower()
            if htype == "antibaryon":
                w = w.adjoint()
            src_parts.append(w)
            if si is not None:
                src_spins.append((si, htype))
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    # Reject unpaired external baryon spin indices (NEVER silently sum unmatched spins!)
    if len(sink_spins) != len(src_spins):
        return {
            "ok": False,
            "error_code": "unpaired_baryon_spin_indices",
            "error": (
                f"Mismatched external baryon/antibaryon spin count: sink has {len(sink_spins)} "
                f"open baryon spin index/indices while source has {len(src_spins)}. "
                "Every external baryon spin index must be paired with a spin projector."
            ),
        }

    # Build sink product in declared order: O_snk = O_1 * O_2 * ... * O_n
    wick_sink = sink_parts[0]
    for p in sink_parts[1:]:
        wick_sink = wick_sink * p

    # Build source product in declared order FIRST, then take adjoint ONCE on the whole
    # product when conj_source=True: (O_1 * O_2)^dag = O_2^dag * O_1^dag!
    # This preserves the exact Grassmann sign (-1)^(3*3) = -1 for multi-baryon operators!
    wick_src = src_parts[0]
    for p in src_parts[1:]:
        wick_src = wick_src * p
    if conj_source:
        wick_src = wick_src.adjoint()

    # Pair baryon spin indices by original hadron index (SpinIndex objects are preserved across .adjoint())
    spin_conn: Any = 1
    for (si_snk, pname, _snk_type), (si_src, _src_type) in zip(sink_spins, src_spins):
        if pname == "P_plus":
            spin_conn = spin_conn * SpinProjector.P_plus(si_src, si_snk)
        else:
            spin_conn = spin_conn * SpinProjector.P_minus(si_src, si_snk)

    try:
        corr = Correlator(
            spin_conn * wick_sink * wick_src,
            max_pairings=max_pairings,
            skip_same_point=bool(connected_only),
        )
        corr.simplify(degenerate=False, order=["x", "y"])
    except WickComplexityError as exc:
        return {
            "ok": False,
            "error_code": "wick_complexity_limit",
            "error": str(exc),
        }
    except ValueError as exc:
        return {"ok": False, "error": f"Multi-hadron Wick contraction failed: {exc}"}

    observed_projs: set[str] = set()
    for term in corr.terms:
        for t_tensor in term.tensors:
            if isinstance(t_tensor, SpinProjectorTensor):
                observed_projs.add(_proj_kind_from_factors(t_tensor.factors))

    uproj = sorted(observed_projs)
    if uproj == ["P_plus"]:
        proj_map = {"P_plus": "Tmat"}
    elif uproj == ["P_minus"]:
        proj_map = {"P_minus": "Tmat"}
    else:
        proj_map = {"P_plus": "Tmat_P", "P_minus": "Tmat_M"}

    used_basis: set[int] = set()
    needs_eps = False
    needs_tmat = False
    sink_loops: set[str] = set()
    source_loops: set[str] = set()
    sink_terms: list[dict[str, Any]] = []
    disconnected_omitted = bool(corr.pruned_disconnected)
    used_interleaved = False

    for term in corr.terms:
        term_projs = [
            _proj_kind_from_factors(t_tensor.factors)
            for t_tensor in term.tensors
            if isinstance(t_tensor, SpinProjectorTensor)
        ]

        # Try readable ASCII string subscripts first; if color/spin alphabet is exhausted
        # (e.g. 4+ baryons needing >21 color labels), fall back seamlessly to collision-free
        # interleaved integer labels `contract(op0, (0,1,...), ..., (1,))`!
        try:
            fac, raw_einsum, ops = term.to_einsum()
            use_interleaved = False
            idx_tuples: list[tuple[int, ...]] | None = None
        except ValueError as exc:
            if "too many indices" not in str(exc):
                raise
            fac, idx_tuples, ops = term.to_einsum_interleaved(
                lattice_axes=_LATTICE_AXES,
                fixed_locations=("y",),
            )
            raw_einsum = ""
            use_interleaved = True
            used_interleaved = True

        if connected_only and _is_disconnected(ops):
            disconnected_omitted = True
            continue

        pyq_ops: list[str] = []
        op_has_lattice: list[bool] = []
        tmat_idx = 0
        for op in ops:
            if op == "1":
                pyq_ops.append("cp.asarray(1.0, dtype=cp.complex128)")
                op_has_lattice.append(False)
            elif op == "epsilon":
                needs_eps = True
                pyq_ops.append("epsilon")
                op_has_lattice.append(False)
            elif op == "projector":
                needs_tmat = True
                pname = term_projs[tmat_idx] if tmat_idx < len(term_projs) else "P_plus"
                pyq_ops.append(proj_map[pname])
                op_has_lattice.append(False)
                tmat_idx += 1
            elif op.startswith("gamma("):
                g_idx = int(op[6:-1])
                used_basis.add(g_idx)
                pyq_ops.append(BASIS_VAR_INFO[g_idx][0])
                op_has_lattice.append(False)
            elif op.startswith("propag_"):
                pexpr, has_lat = _map_propag_operand(op, sink_loops, source_loops)
                pyq_ops.append(pexpr)
                op_has_lattice.append(has_lat)
            else:
                raise ValueError(f"Unexpected wicklib operand in multi_hadron_2pt: {op!r}")

        if not any(op_has_lattice):
            return {
                "ok": False,
                "error": (
                    "Multi-hadron contraction term has no sink-site lattice axes; "
                    "cannot project onto time slices `->t`."
                ),
            }

        sign_val = int(round(fac.real if isinstance(fac, complex) else fac))

        if not use_interleaved:
            lhs_groups = [g.strip() for g in raw_einsum.split("->", 1)[0].split(",") if g.strip()]
            final_groups: list[str] = []
            for grp, has_lat in zip(lhs_groups, op_has_lattice):
                if grp.startswith("..."):
                    # Strip `...` for fixed source-site loops (`prop_*_y_y`),
                    # replace `...` with `wtzyx` ONLY for running sink-site fields!
                    final_groups.append(("wtzyx" + grp[3:]) if has_lat else grp[3:])
                else:
                    final_groups.append(grp)
            einsum_str = ",".join(final_groups) + "->t"
            sink_terms.append(
                {
                    "sign": sign_val,
                    "format": "subscripts",
                    "einsum": einsum_str,
                    "operands": pyq_ops,
                }
            )
        else:
            assert idx_tuples is not None
            sink_terms.append(
                {
                    "sign": sign_val,
                    "format": "interleaved",
                    "einsum": None,
                    "index_tuples": [list(t) for t in idx_tuples],
                    "output_axes": [1],  # time axis t
                    "operands": pyq_ops,
                }
            )

    if not sink_terms:
        return {
            "ok": False,
            "error": "No valid Wick contraction terms generated for multi_hadron_2pt.",
        }

    # Build self-contained executable code snippet (never writes files to cwd!)
    lines: list[str] = [
        "# ═══════════════════════════════════════════════════════",
        f"# Multi-hadron 2pt: {clean_out_name}",
        f"#   Hadrons in sink:   {len(sink_specs)}",
        f"#   Hadrons in source: {len(src_specs)}",
        f"#   Topologies:        {len(sink_terms)}",
    ]
    if used_interleaved:
        lines.append(
            "#   Labeling:          interleaved integer axes (0,1,2,3,4)=(w,t,z,y,x) -> (1,) [collision-free]"
        )
    if source_loops or sink_loops:
        lines.append("#   Disconnected loop input contract:")
        if source_loops:
            lines.append(
                f"#     Fixed source loops {sorted(source_loops)}: shape (4, 4, 3, 3) at fixed source y (NO wtzyx axes)."
            )
        if sink_loops:
            lines.append(
                f"#     Sink site loops    {sorted(sink_loops)}: LatticePropagator .data over running sink wtzyx."
            )
    lines.extend(["# ═══════════════════════════════════════════════════════", ""])

    if needs_eps:
        lines.extend(
            [
                "epsilon = cp.zeros((3, 3, 3), dtype=cp.complex128)",
                "epsilon[0, 1, 2] = epsilon[1, 2, 0] = epsilon[2, 0, 1] = 1.0",
                "epsilon[0, 2, 1] = epsilon[2, 1, 0] = epsilon[1, 0, 2] = -1.0",
                "",
            ]
        )

    already_defined: set[int] = set()
    if needs_tmat:
        lines.append("I4 = cp.eye(4, dtype=cp.complex128)")
        lines.append("Gt = cp.asarray(gamma.gamma(8), dtype=cp.complex128)")
        already_defined.update({0, 8})
        for p in uproj:
            tname = proj_map[p]
            if p == "P_plus":
                lines.append(f"{tname} = 0.5 * (I4 + Gt)  # P_plus")
            else:
                lines.append(f"{tname} = 0.5 * (I4 - Gt)  # P_minus")

    extra_basis = [idx for idx in sorted(used_basis) if idx not in already_defined]
    if extra_basis:
        lines.extend(basis_def_lines(extra_basis))
    if needs_tmat or extra_basis:
        lines.append("")

    lines.append(
        f"# Sum over {len(sink_terms)} Wick topologies (retry optimize='dp' on OOM; never silently skip!)"
    )
    lines.append("two_pt_local = 0")
    lines.append("")

    for idx_t, st in enumerate(sink_terms):
        sgn = st["sign"]
        ops = st["operands"]
        if st["format"] == "subscripts":
            einsum = st["einsum"]
            ops_formatted = ", ".join(ops)
            call_default = f'contract("{einsum}", {ops_formatted})'
            call_dp = f'contract("{einsum}", {ops_formatted}, optimize="dp")'
        else:
            interleaved_parts = []
            for op, ax in zip(ops, st["index_tuples"]):
                interleaved_parts.append(f"{op}, {tuple(ax)}")
            interleaved_parts.append("(1,)")
            args_str = ", ".join(interleaved_parts)
            call_default = f"contract({args_str})"
            call_dp = f"contract({args_str}, optimize=\"dp\")"

        lines.append(f"# Topology {idx_t} (sign={sgn:+d})")
        lines.append("try:")
        lines.append(f"    _term = {call_default}")
        lines.append("except (cp.cuda.memory.OutOfMemoryError, MemoryError):")
        lines.append("    cp.get_default_memory_pool().free_all_blocks()")
        lines.append(f"    _term = {call_dp}")
        if sgn == 1:
            lines.append("two_pt_local = two_pt_local + _term")
        elif sgn == -1:
            lines.append("two_pt_local = two_pt_local - _term")
        else:
            lines.append(f"two_pt_local = two_pt_local + ({sgn}) * _term")
        lines.append("del _term")
        lines.append("cp.get_default_memory_pool().free_all_blocks()")
        lines.append("")

    lines.append("# MPI gather (convert CuPy -> NumPy with .get() first!)")
    lines.append("two_pt_result = core.gatherLattice(two_pt_local.get(), [0, -1, -1, -1])")

    code = "\n".join(lines) + "\n"
    compile(code, "<multi_hadron_2pt>", "exec")

    return {
        "ok": True,
        "einsum_type": "multi_hadron_2pt",
        "out_name": clean_out_name,
        "n_hadrons": len(sink_specs),
        "n_topologies": len(sink_terms),
        "projectors_used": uproj,
        "used_interleaved_labels": used_interleaved,
        "requires_loop_inputs": {
            "source_matrices": sorted(source_loops),
            "sink_fields": sorted(sink_loops),
        },
        "disconnected_omitted": disconnected_omitted,
        "sink_terms": sink_terms,
        "code": code,
    }
