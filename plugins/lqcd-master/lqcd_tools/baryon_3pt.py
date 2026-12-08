"""Baryon 3-point correlation function Wick contraction & PyQUDA code generator.

Conventions verified numerically to machine precision against ALL 15 tasks in
`benchmark/3pt_baryon/standard/benchmark.py` (proton->proton, Lambda->Lambda,
Lambda->proton, Lambda_c->Lambda, Xi_c->Xi, Lambda_b->Lambda_c, Lambda_b->Lambda,
Lambda_b->proton, Xi->Lambda, Xi_cc->Xi_c, both vector Gx and axial GxG5):
  - TWO-dagger sequential-source pattern:
      1. Build sink block B(x) from the 2 spectator propagators + eps + diquark gammas + Tmat.
      2. First dagger on B: B.data = contract("AB, wtzyxCBji, CD -> wtzyxADij", G5, B.data.conj(), G5)
      3. src_seq = source.sequential12(B, tseq)
      4. with dirac_{seq}.useGauge(gauge_stout): prop_seq = core.invertPropagator(dirac_{seq}, src_seq)
      5. Second dagger on prop_seq: prop_seq_dag = G5 @ prop_seq^dag @ G5
      6. three_pt_local = contract("wtzyxijba, jk, wtzyxkiab -> t", prop_seq_dag.data, Gamma_cur, prop_fwd.data)
      7. C3_t = core.gatherLattice(three_pt_local.get(), [0, -1, -1, -1])
  - Uses a sentinel gamma in wicklib for the current insertion so sink block B is
    strictly invariant under Gamma_cur (works for I4, g1..g5, g1g5..g4g5, etc. with
    zero sign errors and zero hardcoded operand indices!).
"""

from __future__ import annotations

from typing import Any

from .gamma import (
    BASIS_VAR_INFO,
    GammaSpec,
    basis_def_lines,
    flavor_dirac_var,
    flavor_prop_var,
    normalize_flavor,
    parse_gamma,
    validate_tseq,
)
from .wicklib.correlator import Correlator
from .wicklib.gamma import GAMMA_1
from .wicklib.index import ColorIndex, SpinIndex
from .wicklib.operator import Diquark, Quark, QuarkBilinear, SpinProjector
from .wicklib.quark import QuarkField

VALID_PROJECTORS = frozenset({"P_plus", "P_minus"})


def _build_baryon_wick(
    qa: str,
    qb: str,
    qc: str,
    dg_spec: GammaSpec,
    cg_spec: GammaSpec,
    location: str,
):
    ci = ColorIndex.new()
    si = SpinIndex.new()
    diq = Diquark(QuarkField(qa), QuarkField(qb), dg_spec.gamma)
    spec = Quark(QuarkField(qc), cg_spec.gamma)
    return diq.at(location, ci) * spec.at(location, si, ci), si


def _op_role(op: str) -> str:
    if not op.startswith("propag_"):
        return "struct"
    parts = op.split("_")
    if len(parts) < 4:
        return "struct"
    snk, src = parts[2], parts[3]
    if snk == src:
        return "disconnected"
    if (snk, src) == ("z", "y"):
        return "forward"
    if (snk, src) == ("x", "z"):
        return "after"
    if (snk, src) == ("x", "y"):
        return "spectator"
    return "other"


def _unused_letters(groups: list[str]) -> tuple[list[str], list[str]]:
    used = {ch for g in groups for ch in g}
    unused_spin = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in used]
    unused_col = [c for c in "abcdefghijklmnopqrstuvwxyz" if c not in used]
    return unused_spin, unused_col


def _rename_key_indices(groups: list[str], fwd_i: int, after_i: int) -> list[str]:
    """Rename spin/color letters belonging to forward and after propagators for clean output labels."""
    unused_spin, unused_col = _unused_letters(groups)
    fwd_clean = groups[fwd_i].replace("wtzyx", "")
    after_clean = groups[after_i].replace("wtzyx", "")
    key_letters = list(dict.fromkeys(fwd_clean + after_clean))

    rename: dict[str, str] = {}
    si = 0
    ci = 0
    for ch in key_letters:
        if ch.isupper():
            rename[ch] = unused_spin[si]
            si += 1
        else:
            rename[ch] = unused_col[ci]
            ci += 1

    renamed: list[str] = []
    for g in groups:
        if g.startswith("wtzyx"):
            renamed.append("wtzyx" + "".join(rename.get(c, c) for c in g[5:]))
        else:
            renamed.append("".join(rename.get(c, c) for c in g))
    return renamed


def _find_current_gamma_index(
    groups: list[str],
    ops: list[str],
    fwd_i: int,
    after_i: int,
) -> int:
    """Locate the SpinGammaTensor operand belonging to the current J(z) by spin-index matching.

    In J(z) = q_bar_out(z)_{alpha, a} (Gamma_cur)_{alpha, beta} q_in(z)_{beta, a}:
      - after propagator S_out(x, z) has subscripts wtzyx{snk_spin}{alpha}{snk_col}{a} -> alpha = after[1]
      - forward propagator S_in(z, y) has subscripts wtzyx{beta}{src_spin}{a}{src_col} -> beta = fwd[0]
      - current gamma has subscripts "{alpha}{beta}"!
    """
    fwd_sc = groups[fwd_i].replace("wtzyx", "")
    after_sc = groups[after_i].replace("wtzyx", "")
    target_sub = after_sc[1] + fwd_sc[0]
    for i, (g, op) in enumerate(zip(groups, ops)):
        if op.startswith("gamma(") and g == target_sub:
            return i
    raise ValueError(
        f"Failed to locate current gamma tensor matching spin subscript {target_sub!r} in ops={ops}"
    )


def generate_baryon_3pt(
    src_a: str,
    src_b: str,
    src_c: str,
    snk_a: str,
    snk_b: str,
    snk_c: str,
    current_antiquark: str,
    current_quark: str,
    gamma_cur: str = "gamma1",
    projector: str = "P_plus",
    diquark_gamma_snk: str = "Cg5",
    diquark_gamma_src: str = "Cg5",
    c_gamma_snk: str = "I4",
    c_gamma_src: str = "I4",
    tseq: int | str = 8,
    *,
    connected_only: bool = True,
) -> dict[str, Any]:
    """Generate validated PyQUDA sequential-source code for a baryon 3pt function."""
    sa = normalize_flavor(src_a, field_name="src_a")
    sb = normalize_flavor(src_b, field_name="src_b")
    sc = normalize_flavor(src_c, field_name="src_c")
    ka = normalize_flavor(snk_a, field_name="snk_a")
    kb = normalize_flavor(snk_b, field_name="snk_b")
    kc = normalize_flavor(snk_c, field_name="snk_c")
    cur_out = normalize_flavor(current_antiquark, field_name="current_antiquark")
    cur_in = normalize_flavor(current_quark, field_name="current_quark")

    if projector not in VALID_PROJECTORS:
        raise ValueError(
            f"Unknown projector {projector!r} for baryon_3pt. Supported values: 'P_plus', 'P_minus'."
        )

    cur_spec = parse_gamma(gamma_cur)
    dg_snk = parse_gamma(diquark_gamma_snk)
    dg_src = parse_gamma(diquark_gamma_src)
    cg_snk = parse_gamma(c_gamma_snk)
    cg_src = parse_gamma(c_gamma_src)

    # Fermi-statistics vanishing checks for sink and source diquarks
    if ka == kb and dg_snk.is_antisymmetric:
        return {
            "ok": False,
            "error_code": "vanishing_identical_flavor_diquark",
            "error": (
                f"Sink identical-flavor diquark ({ka}, {kb}) with antisymmetric "
                f"diquark_gamma_snk={dg_snk.raw!r} vanishes identically by Fermi statistics."
            ),
            "recommendation": "Use a symmetric diquark gamma such as 'Cg1' (= C@gamma_x).",
        }
    if sa == sb and dg_src.is_antisymmetric:
        return {
            "ok": False,
            "error_code": "vanishing_identical_flavor_diquark",
            "error": (
                f"Source identical-flavor diquark ({sa}, {sb}) with antisymmetric "
                f"diquark_gamma_src={dg_src.raw!r} vanishes identically by Fermi statistics."
            ),
            "recommendation": "Use a symmetric diquark gamma such as 'Cg1' (= C@gamma_x).",
        }

    tseq_expr = validate_tseq(tseq)

    # Build wicklib operators using sentinel GAMMA_1 (index=1, factor=+1) for current
    # so the extracted sink block B is strictly independent of Gamma_cur (works for I4,
    # g1..g5, g1g5..g4g5, etc. without sign errors or index-0 elimination!).
    w_snk, si_snk = _build_baryon_wick(ka, kb, kc, dg_snk, cg_snk, "x")
    w_src, si_src = _build_baryon_wick(sa, sb, sc, dg_src, cg_src, "y")
    w_cur = QuarkBilinear(QuarkField(cur_out), QuarkField(cur_in), GAMMA_1).at("z")

    proj_op = (
        SpinProjector.P_plus(si_src, si_snk)
        if projector == "P_plus"
        else SpinProjector.P_minus(si_src, si_snk)
    )

    try:
        corr = Correlator(proj_op * w_snk * w_cur * w_src.adjoint())
        corr.simplify(degenerate=False)
    except ValueError as exc:
        return {
            "ok": False,
            "error": (
                f"Flavor conservation violated in baryon_3pt: {exc}. "
                f"Got src=({sa},{sb},{sc}), snk=({ka},{kb},{kc}), "
                f"current=bar({cur_out}) Gamma {cur_in}."
            ),
        }

    used_basis: set[int] = set()
    sink_terms: list[dict[str, Any]] = []
    disconnected_omitted = False

    for term in corr.terms:
        fac, raw_einsum, ops = term.to_einsum()
        roles = [_op_role(op) for op in ops]
        if "disconnected" in roles:
            if connected_only:
                disconnected_omitted = True
                continue
            return {
                "ok": False,
                "error_code": "unsupported_disconnected_diagrams",
                "error": (
                    f"baryon_3pt for ({sa},{sb},{sc}) -> ({ka},{kb},{kc}) via bar({cur_out}) {cur_in} "
                    "contains disconnected quark-loop diagrams, which require all-to-all/stochastic "
                    "loop estimators not emitted by this sequential-source generator. "
                    "Pass connected_only=True for the connected 3pt correlator."
                ),
            }

        fwd_indices = [i for i, r in enumerate(roles) if r == "forward"]
        after_indices = [i for i, r in enumerate(roles) if r == "after"]
        if len(fwd_indices) != 1 or len(after_indices) != 1:
            continue

        fwd_i = fwd_indices[0]
        after_i = after_indices[0]
        einsum = raw_einsum.replace("...", "wtzyx")
        groups = [g.strip() for g in einsum.split("->")[0].split(",") if g.strip()]

        cur_g_i = _find_current_gamma_index(groups, ops, fwd_i, after_i)
        renamed_groups = _rename_key_indices(groups, fwd_i, after_i)

        remove = {cur_g_i, fwd_i, after_i}
        sink_groups = [renamed_groups[i] for i in range(len(groups)) if i not in remove]
        sink_ops = [ops[i] for i in range(len(ops)) if i not in remove]

        fwd_sc = renamed_groups[fwd_i].replace("wtzyx", "")
        after_sc = renamed_groups[after_i].replace("wtzyx", "")
        # Free indices of B(x): (fwd_src_spin, after_snk_spin, fwd_src_col, after_snk_col)
        out_label = f"wtzyx{fwd_sc[1]}{after_sc[0]}{fwd_sc[3]}{after_sc[2]}"
        if len(out_label) != 9:
            continue

        pyq_ops: list[str] = []
        for op in sink_ops:
            if op == "epsilon":
                pyq_ops.append("eps")
            elif op == "projector":
                pyq_ops.append("Tmat")
            elif op.startswith("gamma("):
                g_idx = int(op[6:-1])
                used_basis.add(g_idx)
                pyq_ops.append(BASIS_VAR_INFO[g_idx][0])
            elif op.startswith("propag_"):
                flav = op.split("_")[1]
                pyq_ops.append(f"{flavor_prop_var(flav)}.data")
            else:
                raise ValueError(f"Unexpected sink operand in baryon_3pt: {op!r}")

        sign_val = int(round(fac.real if isinstance(fac, complex) else fac))
        sink_einsum = ",".join(sink_groups) + f"->{out_label}"
        sink_terms.append(
            {
                "sign": sign_val,
                "einsum": sink_einsum,
                "operands": pyq_ops,
            }
        )

    if not sink_terms:
        return {
            "ok": False,
            "error": (
                f"No connected baryon_3pt Wick contraction terms found for "
                f"src=({sa},{sb},{sc}) -> snk=({ka},{kb},{kc}) with current=bar({cur_out}) {cur_spec.raw} {cur_in}."
            ),
        }

    prop_fwd = flavor_prop_var(cur_in)
    dirac_seq = flavor_dirac_var(cur_out)

    # Basis definitions (I4, G5, Gt are always emitted explicitly)
    extra_basis = [idx for idx in sorted(used_basis) if idx not in (0, 8, 15)]
    tmat_expr = "0.5 * (I4 + Gt)  # P_plus" if projector == "P_plus" else "0.5 * (I4 - Gt)  # P_minus"

    lines: list[str] = [
        "# ═══════════════════════════════════════════════════════",
        f"# Baryon 3pt (TWO-DAGGER sequential source): "
        f"({sa},{sb},{sc}) -> ({ka},{kb},{kc}) via bar({cur_out}) {cur_spec.raw} {cur_in}",
        f"#   Projector: {projector}  |  Absolute global sink timeslice t_sink = {tseq_expr}  |  Connected topologies: {len(sink_terms)}",
    ]
    if disconnected_omitted:
        lines.append("#   Disconnected quark-loop diagram(s) omitted (connected_only=True).")
    lines.extend(
        [
            "#   CRITICAL: Baryon 3pt uses TWO daggers (first on sink block B, second on prop_seq).",
            "# ═══════════════════════════════════════════════════════",
            "",
            "I4 = cp.eye(4, dtype=cp.complex128)",
            "G5 = cp.asarray(gamma.gamma(15), dtype=cp.complex128)",
            "Gt = cp.asarray(gamma.gamma(8), dtype=cp.complex128)",
            f"Gamma_cur = cp.asarray({cur_spec.pyquda_expr}, dtype=cp.complex128)  # {cur_spec.raw}",
            f"Tmat = {tmat_expr}",
            *basis_def_lines(extra_basis),
            "",
            "# Epsilon tensor (GPU)",
            "eps = cp.zeros((3, 3, 3), dtype=cp.complex128)",
            "eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0",
            "eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0",
            "",
            f"# Step 1: Sink block B (sum over {len(sink_terms)} connected Wick topologies)",
            "B = core.LatticePropagator(latt_info)",
            "B.data = (",
        ]
    )

    for idx_t, st in enumerate(sink_terms):
        sgn = st["sign"]
        if sgn == 1:
            prefix = "+ " if idx_t > 0 else "  "
        elif sgn == -1:
            prefix = "- "
        else:
            prefix = f"+ ({sgn}) * " if idx_t > 0 else f"({sgn}) * "
        ops_str = ", ".join(st["operands"])
        lines.append(
            f"    {prefix}contract(\"{st['einsum']}\", {ops_str})  # topo {idx_t}"
        )

    lines.extend(
        [
            ")",
            "",
            "# Step 2: First G5-dagger on sink block B",
            "B.data = contract(",
            '    "AB, wtzyxCBji, CD -> wtzyxADij",',
            "    G5, B.data.conj(), G5,",
            ")",
            "",
            "# Step 3: Sequential source and inversion",
            f"src_seq = source.sequential12(B, {tseq_expr})",
            f"with {dirac_seq}.useGauge(gauge_stout):",
            f"    prop_seq = core.invertPropagator({dirac_seq}, src_seq)",
            "",
            "# Step 4: Second G5-dagger on sequential propagator",
            "prop_seq_dag = core.LatticePropagator(latt_info)",
            "prop_seq_dag.data = contract(",
            '    "AB, wtzyxCBji, CD -> wtzyxADij",',
            "    G5, prop_seq.data.conj(), G5,",
            ")",
            "",
            f"# Step 5: Current insertion trace Tr[ prop_seq_dag @ Gamma_cur @ {prop_fwd} ]",
            "three_pt_local = contract(",
            '    "wtzyxijba, jk, wtzyxkiab -> t",',
            f"    prop_seq_dag.data, Gamma_cur, {prop_fwd}.data,",
            ")",
            "",
            "# Step 6: MPI gather (convert CuPy -> NumPy with .get() first!)",
            "C3_t = core.gatherLattice(three_pt_local.get(), [0, -1, -1, -1])",
        ]
    )

    code = "\n".join(lines) + "\n"
    compile(code, "<baryon_3pt>", "exec")

    return {
        "ok": True,
        "einsum_type": "baryon_3pt",
        "src_quarks": [sa, sb, sc],
        "snk_quarks": [ka, kb, kc],
        "current_antiquark": cur_out,
        "current_quark": cur_in,
        "gamma_cur": cur_spec.raw,
        "gamma_cur_bitmask": cur_spec.index,
        "projector": projector,
        "tseq": tseq_expr,
        "forward_var": prop_fwd,
        "sequential_dirac": dirac_seq,
        "n_topologies": len(sink_terms),
        "sink_terms": sink_terms,
        "disconnected_omitted": disconnected_omitted,
        "code": code,
    }
